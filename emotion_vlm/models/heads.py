from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class EmotionDistributionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_emotions: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_emotions),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class QueryConditionedRegionHead(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, method: str = "similarity") -> None:
        super().__init__()
        self.method = method
        self.patch_proj = nn.Linear(hidden_dim, hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        if method == "cross_attention":
            self.query_to_patch = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            self.output = nn.Linear(hidden_dim, 1)

    def forward(self, patch_tokens: torch.Tensor, query_embeddings: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        batch_size, num_patches, _ = patch_tokens.shape
        if query_embeddings.dim() == 4:
            query_embeddings = query_embeddings.mean(dim=2)
        elif query_embeddings.dim() != 3:
            raise ValueError(f"Unsupported query embedding shape: {tuple(query_embeddings.shape)}")

        num_queries = query_embeddings.size(1)
        projected_patches = self.patch_proj(patch_tokens)
        projected_queries = self.query_proj(query_embeddings)

        if self.method == "cross_attention":
            _, attention_weights = self.query_to_patch(
                projected_queries,
                projected_patches,
                projected_patches,
                need_weights=True,
                average_attn_weights=False,
            )
            logits = _normalize_attention_logits(attention_weights, num_queries=num_queries, num_patches=num_patches)
        else:
            patch_norm = torch.nn.functional.normalize(projected_patches, dim=-1)
            query_norm = torch.nn.functional.normalize(projected_queries, dim=-1)
            logits = torch.einsum("bqh,bph->bqp", query_norm, patch_norm) / self.temperature.clamp_min(1e-4)

        height, width = infer_patch_grid(num_patches)
        return logits.view(batch_size, num_queries, height, width), (height, width)


def infer_patch_grid(num_patches: int) -> Tuple[int, int]:
    root = int(math.sqrt(num_patches))
    if root * root == num_patches:
        return root, root
    for height in range(root, 0, -1):
        if num_patches % height == 0:
            return height, num_patches // height
    return 1, num_patches


def _normalize_attention_logits(
    attention_weights: torch.Tensor,
    num_queries: int,
    num_patches: int,
) -> torch.Tensor:
    if attention_weights.dim() == 3:
        if attention_weights.size(1) == num_queries and attention_weights.size(2) == num_patches:
            return attention_weights
        if attention_weights.size(1) == num_patches and attention_weights.size(2) == num_patches:
            return attention_weights.mean(dim=1, keepdim=True).expand(-1, num_queries, -1)

    if attention_weights.dim() == 4:
        if attention_weights.size(2) == num_queries and attention_weights.size(3) == num_patches:
            return attention_weights.mean(dim=1)
        if attention_weights.size(1) == num_queries and attention_weights.size(2) == num_patches and attention_weights.size(3) == num_patches:
            return attention_weights.mean(dim=2)
        if attention_weights.size(1) == num_patches and attention_weights.size(2) == num_patches:
            reduced = attention_weights.mean(dim=1).mean(dim=1, keepdim=True)
            return reduced.expand(-1, num_queries, -1)

    raise ValueError(f"Unsupported attention weight shape: {tuple(attention_weights.shape)}")
