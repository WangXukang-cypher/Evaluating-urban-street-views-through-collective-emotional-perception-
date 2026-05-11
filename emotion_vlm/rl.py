from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from emotion_vlm.faithfulness import deletion_keep_masks
from emotion_vlm.region import normalize_map


@torch.no_grad()
def compute_policy_reward(
    outputs: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    reward_weights: Dict[str, float] | None = None,
) -> Dict[str, torch.Tensor]:
    reward_weights = reward_weights or {}
    w_alignment = float(reward_weights.get("alignment", 1.0))
    w_stability = float(reward_weights.get("stability", 0.5))
    w_coverage = float(reward_weights.get("coverage", 0.5))
    w_sparsity = float(reward_weights.get("sparsity", 0.25))
    w_overlap = float(reward_weights.get("overlap", 0.25))
    w_deletion = float(reward_weights.get("deletion_margin", 0.2))
    w_reason_conf = float(reward_weights.get("reasoning_confidence", 0.2))
    w_reason_align = float(reward_weights.get("reasoning_alignment", 0.3))

    region_maps = outputs["region_maps"]
    selector_mask = outputs["selector_patch_mask"]
    pooled_scores = normalize_map(region_maps).flatten(start_dim=2).mean(dim=-1)
    alignment = 1.0 - torch.abs(pooled_scores - targets).mean(dim=-1)

    delete_mask, keep_mask = deletion_keep_masks(region_maps, fraction=0.2)
    sparsity_reward = 1.0 - selector_mask.flatten(start_dim=2).mean(dim=-1).mean(dim=-1)
    stability_proxy = F.cosine_similarity(
        normalize_map(region_maps).flatten(start_dim=2),
        normalize_map(region_maps * selector_mask).flatten(start_dim=2),
        dim=-1,
    ).mean(dim=-1)
    coverage = (region_maps * selector_mask).flatten(start_dim=2).sum(dim=-1) / region_maps.flatten(start_dim=2).sum(dim=-1).clamp_min(1e-6)
    coverage = coverage.mean(dim=-1)
    overlap = selector_overlap(selector_mask)
    keep_energy = (region_maps * keep_mask).flatten(start_dim=2).sum(dim=-1)
    delete_energy = (region_maps * delete_mask).flatten(start_dim=2).sum(dim=-1)
    deletion_margin = ((keep_energy - delete_energy) / region_maps.flatten(start_dim=2).sum(dim=-1).clamp_min(1e-6)).mean(dim=-1)

    reasoning_confidence = alignment.new_zeros(alignment.shape)
    if outputs.get("reasoning_token_probs") is not None:
        reasoning_confidence = outputs["reasoning_token_probs"].max(dim=-1).values.mean(dim=-1)

    reasoning_alignment = alignment.new_zeros(alignment.shape)
    if outputs.get("reasoning_emotion_logits") is not None:
        reasoning_distribution = torch.softmax(outputs["reasoning_emotion_logits"], dim=-1)
        reasoning_alignment = 1.0 - torch.abs(reasoning_distribution - targets).mean(dim=-1)

    reward = (
        w_alignment * alignment
        + w_stability * stability_proxy
        + w_coverage * coverage
        + w_sparsity * sparsity_reward
        - w_overlap * overlap
        + w_deletion * deletion_margin
        + w_reason_conf * reasoning_confidence
        + w_reason_align * reasoning_alignment
    )
    baseline = reward.mean()
    return {
        "reward": reward,
        "advantage": reward - baseline,
        "alignment_reward": alignment.mean(),
        "stability_reward": stability_proxy.mean(),
        "coverage_reward": coverage.mean(),
        "overlap_penalty": overlap.mean(),
        "deletion_margin_reward": deletion_margin.mean(),
        "reasoning_confidence_reward": reasoning_confidence.mean(),
        "reasoning_alignment_reward": reasoning_alignment.mean(),
    }


def policy_gradient_loss(
    outputs: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    entropy_weight: float,
    reward_weights: Dict[str, float] | None = None,
) -> Dict[str, torch.Tensor]:
    rewards = compute_policy_reward(outputs, targets, reward_weights=reward_weights)
    log_probs = outputs["selector_log_probs"].mean(dim=-1)
    entropy = outputs["selector_entropy"].mean(dim=-1)
    policy_loss = -(rewards["advantage"].detach() * log_probs).mean() - entropy_weight * entropy.mean()
    return {
        "policy_loss": policy_loss,
        "policy_reward": rewards["reward"].mean(),
        "alignment_reward": rewards["alignment_reward"],
        "stability_reward": rewards["stability_reward"],
        "coverage_reward": rewards["coverage_reward"],
        "overlap_penalty": rewards["overlap_penalty"],
        "deletion_margin_reward": rewards["deletion_margin_reward"],
        "reasoning_confidence_reward": rewards["reasoning_confidence_reward"],
        "reasoning_alignment_reward": rewards["reasoning_alignment_reward"],
    }


def selector_overlap(selector_mask: torch.Tensor) -> torch.Tensor:
    flattened = normalize_map(selector_mask).flatten(start_dim=2)
    num_queries = flattened.size(1)
    loss = flattened.new_zeros(flattened.size(0))
    pairs = 0
    for left in range(num_queries):
        for right in range(left + 1, num_queries):
            loss = loss + (flattened[:, left] * flattened[:, right]).mean(dim=-1)
            pairs += 1
    return loss / max(pairs, 1)
