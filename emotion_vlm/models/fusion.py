from __future__ import annotations

import torch
import torch.nn as nn


class ConcatMLPFusion(nn.Module):
    def __init__(self, image_dim: int, text_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(image_dim + text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        image_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        image_global: torch.Tensor,
        text_global: torch.Tensor,
    ) -> dict:
        fused = self.net(torch.cat([image_global, text_global], dim=-1))
        return {
            "global_repr": fused,
            "image_tokens": image_tokens,
            "text_tokens": text_tokens,
            "image_global": image_global,
        }


class CrossAttentionFusion(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.image_to_text = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.text_to_image = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.image_norm = nn.LayerNorm(hidden_dim)
        self.text_norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        image_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        image_global: torch.Tensor,
        text_global: torch.Tensor,
    ) -> dict:
        image_attended, _ = self.image_to_text(image_tokens, text_tokens, text_tokens, need_weights=False)
        text_attended, _ = self.text_to_image(text_tokens, image_tokens, image_tokens, need_weights=False)
        image_tokens = self.image_norm(image_tokens + image_attended)
        text_tokens = self.text_norm(text_tokens + text_attended)
        image_pooled = image_tokens.mean(dim=1)
        text_pooled = text_tokens.mean(dim=1)
        global_repr = self.output(torch.cat([image_pooled + image_global, text_pooled + text_global], dim=-1))
        return {
            "global_repr": global_repr,
            "image_tokens": image_tokens,
            "text_tokens": text_tokens,
            "image_global": image_pooled + image_global,
        }


class DualStreamFusion(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.semantic_to_detail = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.detail_to_semantic = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.semantic_norm = nn.LayerNorm(hidden_dim)
        self.detail_norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(
        self,
        semantic_tokens: torch.Tensor,
        detail_tokens: torch.Tensor,
        semantic_global: torch.Tensor,
        detail_global: torch.Tensor,
        text_global: torch.Tensor,
    ) -> dict:
        semantic_ctx, _ = self.semantic_to_detail(semantic_tokens, detail_tokens, detail_tokens, need_weights=False)
        detail_ctx, _ = self.detail_to_semantic(detail_tokens, semantic_tokens, semantic_tokens, need_weights=False)
        semantic_tokens = self.semantic_norm(semantic_tokens + semantic_ctx)
        detail_tokens = self.detail_norm(detail_tokens + detail_ctx)
        gate = self.gate(torch.cat([semantic_global, detail_global, text_global], dim=-1))
        image_global = gate * semantic_global + (1.0 - gate) * detail_global
        image_tokens = torch.cat([semantic_tokens, detail_tokens], dim=1)
        return {
            "image_tokens": image_tokens,
            "image_global": image_global,
            "semantic_tokens": semantic_tokens,
            "detail_tokens": detail_tokens,
        }
