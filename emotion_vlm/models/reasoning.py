from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

from emotion_vlm.models.heads import EmotionDistributionHead, QueryConditionedRegionHead


class EvidenceSelectorPolicy(nn.Module):
    def __init__(self, hidden_dim: int, selector_ratios: Sequence[float]) -> None:
        super().__init__()
        self.selector_ratios = list(selector_ratios)
        self.policy = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(self.selector_ratios)),
        )

    def forward(
        self,
        query_embeddings: torch.Tensor,
        coarse_scores: torch.Tensor,
        global_repr: torch.Tensor,
        training: bool,
    ) -> Dict[str, torch.Tensor]:
        global_expanded = global_repr.unsqueeze(1).expand(-1, query_embeddings.size(1), -1)
        coarse_expanded = coarse_scores.unsqueeze(-1).expand_as(query_embeddings)
        logits = self.policy(torch.cat([query_embeddings, global_expanded, coarse_expanded], dim=-1))
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample() if training else logits.argmax(dim=-1)
        ratios = query_embeddings.new_tensor(self.selector_ratios)[actions]
        return {
            "action_logits": logits,
            "actions": actions,
            "selected_ratios": ratios,
            "log_probs": dist.log_prob(actions),
            "entropy": dist.entropy(),
        }


class ExplicitReasoningTokenBranch(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_emotions: int,
        num_tokens: int,
        dropout: float,
        temperature: float,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.temperature = max(float(temperature), 1e-4)
        self.feature_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.token_head = nn.Linear(hidden_dim, num_tokens)
        self.token_embeddings = nn.Parameter(torch.randn(num_tokens, hidden_dim) * 0.02)
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        query_embeddings: torch.Tensor,
        evidence_context: torch.Tensor,
        global_repr: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        global_expanded = global_repr.unsqueeze(1).expand(-1, query_embeddings.size(1), -1)
        reasoning_features = self.feature_proj(
            torch.cat([query_embeddings, evidence_context, global_expanded], dim=-1)
        )
        token_logits = self.token_head(reasoning_features) / self.temperature
        token_probs = torch.softmax(token_logits, dim=-1)
        token_features = torch.matmul(token_probs, self.token_embeddings)
        emotion_logits = self.emotion_head(torch.cat([reasoning_features, token_features], dim=-1)).squeeze(-1)
        return {
            "reasoning_token_logits": token_logits,
            "reasoning_token_probs": token_probs,
            "reasoning_token_features": token_features,
            "reasoning_emotion_logits": emotion_logits,
        }


class CoarseToFineReasoner(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_emotions: int,
        selector_ratios: Sequence[float],
        region_method: str,
        dropout: float,
        explicit_reasoning_cfg: Dict | None = None,
    ) -> None:
        super().__init__()
        self.num_emotions = num_emotions
        self.coarse_region_head = QueryConditionedRegionHead(hidden_dim, num_heads, method=region_method)
        self.selector = EvidenceSelectorPolicy(hidden_dim, selector_ratios)
        self.evidence_refine = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.evidence_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.image_norm = nn.LayerNorm(hidden_dim)
        self.refined_region_head = QueryConditionedRegionHead(hidden_dim, num_heads, method=region_method)
        self.refined_global = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.final_head = EmotionDistributionHead(hidden_dim, hidden_dim, num_emotions, dropout)
        explicit_reasoning_cfg = explicit_reasoning_cfg or {}
        explicit_enabled = bool(explicit_reasoning_cfg.get("enabled", False))
        self.explicit_reasoning = None
        if explicit_enabled:
            self.explicit_reasoning = ExplicitReasoningTokenBranch(
                hidden_dim=hidden_dim,
                num_emotions=num_emotions,
                num_tokens=int(explicit_reasoning_cfg.get("num_tokens", 16)),
                dropout=dropout,
                temperature=float(explicit_reasoning_cfg.get("temperature", 1.0)),
            )

    def forward(
        self,
        image_tokens: torch.Tensor,
        global_repr: torch.Tensor,
        query_embeddings: torch.Tensor,
        training: bool,
    ) -> Dict[str, torch.Tensor]:
        coarse_region_logits, patch_grid = self.coarse_region_head(image_tokens, query_embeddings)
        coarse_region_maps = torch.sigmoid(coarse_region_logits)
        coarse_scores = coarse_region_maps.flatten(start_dim=2).mean(dim=-1)

        selector_outputs = self.selector(query_embeddings, coarse_scores, global_repr, training=training)
        evidence_tokens, evidence_mask = select_evidence_tokens(
            image_tokens=image_tokens,
            coarse_maps=coarse_region_maps,
            selection_ratios=selector_outputs["selected_ratios"],
        )

        evidence_context = masked_mean(evidence_tokens, evidence_mask)
        global_expanded = global_repr.unsqueeze(1).expand(-1, query_embeddings.size(1), -1)
        refined_queries = self.evidence_refine(torch.cat([query_embeddings, evidence_context, global_expanded], dim=-1))

        flat_evidence, flat_mask = flatten_evidence_tokens(evidence_tokens, evidence_mask)
        attended_image_tokens = image_tokens
        if flat_evidence.size(1) > 0:
            attended, _ = self.evidence_attn(image_tokens, flat_evidence, flat_evidence, need_weights=False)
            attended_image_tokens = self.image_norm(image_tokens + attended)

        refined_region_logits, refined_patch_grid = self.refined_region_head(attended_image_tokens, refined_queries)
        refined_region_maps = torch.sigmoid(refined_region_logits)

        pooled_refined_scores = refined_region_maps.flatten(start_dim=2).mean(dim=-1)
        emotion_weights = torch.softmax(pooled_refined_scores, dim=-1)
        pooled_evidence = (evidence_context * emotion_weights.unsqueeze(-1)).sum(dim=1)
        reasoning_outputs: Dict[str, torch.Tensor] = {}
        explicit_reasoning_repr = global_repr.new_zeros(global_repr.shape)
        if self.explicit_reasoning is not None:
            reasoning_outputs = self.explicit_reasoning(
                query_embeddings=query_embeddings,
                evidence_context=evidence_context,
                global_repr=global_repr,
            )
            reasoning_weights = torch.softmax(reasoning_outputs["reasoning_emotion_logits"], dim=-1)
            explicit_reasoning_repr = (
                reasoning_outputs["reasoning_token_features"] * reasoning_weights.unsqueeze(-1)
            ).sum(dim=1)

        refined_global = self.refined_global(
            torch.cat([global_repr, pooled_evidence + explicit_reasoning_repr], dim=-1)
        )
        emotion_logits = self.final_head(refined_global)

        outputs = {
            "emotion_logits": emotion_logits,
            "coarse_region_logits": coarse_region_logits,
            "coarse_region_maps": coarse_region_maps,
            "region_logits": refined_region_logits,
            "region_maps": refined_region_maps,
            "patch_grid": refined_patch_grid,
            "selector_action_logits": selector_outputs["action_logits"],
            "selector_actions": selector_outputs["actions"],
            "selector_ratios": selector_outputs["selected_ratios"],
            "selector_log_probs": selector_outputs["log_probs"],
            "selector_entropy": selector_outputs["entropy"],
            "selector_patch_mask": evidence_mask_to_patch_mask(evidence_mask, image_tokens.size(1), selector_outputs["selected_ratios"], coarse_region_maps),
            "evidence_context": evidence_context,
            "refined_global": refined_global,
            "coarse_scores": coarse_scores,
        }
        if reasoning_outputs:
            outputs.update(reasoning_outputs)
        else:
            outputs.update(
                {
                    "reasoning_token_logits": None,
                    "reasoning_token_probs": None,
                    "reasoning_token_features": None,
                    "reasoning_emotion_logits": None,
                }
            )
        return outputs


def select_evidence_tokens(
    image_tokens: torch.Tensor,
    coarse_maps: torch.Tensor,
    selection_ratios: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size, num_queries, height, width = coarse_maps.shape
    num_patches = height * width
    patch_scores = coarse_maps.view(batch_size, num_queries, num_patches)
    max_ratio = float(selection_ratios.max().item())
    max_k = max(1, int(num_patches * max_ratio))
    hidden_dim = image_tokens.size(-1)

    evidence_tokens = image_tokens.new_zeros(batch_size, num_queries, max_k, hidden_dim)
    evidence_mask = image_tokens.new_zeros(batch_size, num_queries, max_k)
    for batch_index in range(batch_size):
        for query_index in range(num_queries):
            ratio = float(selection_ratios[batch_index, query_index].item())
            top_k = max(1, int(num_patches * ratio))
            indices = torch.topk(patch_scores[batch_index, query_index], k=top_k, dim=-1).indices
            selected = image_tokens[batch_index].index_select(0, indices)
            evidence_tokens[batch_index, query_index, :top_k] = selected
            evidence_mask[batch_index, query_index, :top_k] = 1.0
    return evidence_tokens, evidence_mask


def evidence_mask_to_patch_mask(
    evidence_mask: torch.Tensor,
    num_patches: int,
    selection_ratios: torch.Tensor,
    coarse_region_maps: torch.Tensor,
) -> torch.Tensor:
    batch_size, num_queries, height, width = coarse_region_maps.shape
    patch_scores = coarse_region_maps.view(batch_size, num_queries, num_patches)
    patch_mask = coarse_region_maps.new_zeros(batch_size, num_queries, num_patches)
    for batch_index in range(batch_size):
        for query_index in range(num_queries):
            ratio = float(selection_ratios[batch_index, query_index].item())
            top_k = max(1, int(num_patches * ratio))
            indices = torch.topk(patch_scores[batch_index, query_index], k=top_k, dim=-1).indices
            patch_mask[batch_index, query_index, indices] = 1.0
    return patch_mask.view(batch_size, num_queries, height, width)


def masked_mean(evidence_tokens: torch.Tensor, evidence_mask: torch.Tensor) -> torch.Tensor:
    weighted = evidence_tokens * evidence_mask.unsqueeze(-1)
    denom = evidence_mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    return weighted.sum(dim=2) / denom


def flatten_evidence_tokens(evidence_tokens: torch.Tensor, evidence_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size, num_queries, max_k, hidden_dim = evidence_tokens.shape
    flat_tokens = evidence_tokens.view(batch_size, num_queries * max_k, hidden_dim)
    flat_mask = evidence_mask.view(batch_size, num_queries * max_k)
    keep = flat_mask.sum(dim=0) > 0
    if keep.any():
        return flat_tokens[:, keep], flat_mask[:, keep]
    return flat_tokens[:, :1], flat_mask[:, :1]
