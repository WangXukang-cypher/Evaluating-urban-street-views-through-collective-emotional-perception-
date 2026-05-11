from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def distribution_loss(logits: torch.Tensor, targets: torch.Tensor, mode: str = "kldiv") -> torch.Tensor:
    if mode == "mse":
        return F.mse_loss(torch.softmax(logits, dim=-1), targets)
    if mode != "kldiv":
        raise ValueError(f"Unsupported distribution loss: {mode}")
    return F.kl_div(F.log_softmax(logits, dim=-1), targets, reduction="batchmean")


def region_consistency_loss(region_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    pooled_logits = region_logits.flatten(start_dim=2).mean(dim=-1)
    return F.kl_div(F.log_softmax(pooled_logits, dim=-1), targets, reduction="batchmean")


def sparsity_loss(region_maps: torch.Tensor) -> torch.Tensor:
    return region_maps.mean()


def diversity_loss(region_maps: torch.Tensor) -> torch.Tensor:
    _, num_queries, _, _ = region_maps.shape
    flattened = F.normalize(region_maps.flatten(start_dim=2), dim=-1)
    loss = region_maps.new_tensor(0.0)
    pairs = 0
    for left in range(num_queries):
        for right in range(left + 1, num_queries):
            loss = loss + (flattened[:, left] * flattened[:, right]).sum(dim=-1).mean()
            pairs += 1
    return loss / max(pairs, 1)


def presence_loss(region_logits: torch.Tensor, targets: torch.Tensor, threshold: float) -> torch.Tensor:
    pooled_logits = region_logits.flatten(start_dim=2).mean(dim=-1)
    present_targets = (targets >= threshold).float()
    return F.binary_cross_entropy_with_logits(pooled_logits, present_targets)


def reasoning_alignment_loss(reasoning_emotion_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.kl_div(F.log_softmax(reasoning_emotion_logits, dim=-1), targets, reduction="batchmean")


def reasoning_entropy_loss(reasoning_token_probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    probs = reasoning_token_probs.clamp_min(eps)
    entropy = -(probs * probs.log()).sum(dim=-1)
    return entropy.mean()


def reasoning_consistency_loss(reasoning_token_features: torch.Tensor, evidence_context: torch.Tensor) -> torch.Tensor:
    cosine = F.cosine_similarity(reasoning_token_features, evidence_context, dim=-1)
    return 1.0 - cosine.mean()


def compute_losses(outputs: Dict[str, torch.Tensor], targets: torch.Tensor, loss_config: Dict) -> Dict[str, torch.Tensor]:
    total = distribution_loss(outputs["emotion_logits"], targets, mode=loss_config["distribution"]["type"])
    values = {"distribution": total}

    if outputs.get("coarse_region_logits") is not None and loss_config.get("coarse_distribution", {}).get("enabled", True):
        coarse_distribution = region_consistency_loss(outputs["coarse_region_logits"], targets)
        values["coarse_distribution"] = coarse_distribution
        total = total + loss_config["coarse_distribution"]["weight"] * coarse_distribution

    if outputs.get("region_logits") is not None:
        consistency = region_consistency_loss(outputs["region_logits"], targets)
        values["region_consistency"] = consistency
        total = total + loss_config["region_consistency"]["weight"] * consistency

        if outputs.get("coarse_region_maps") is not None and loss_config.get("refinement_consistency", {}).get("enabled", True):
            refinement = F.mse_loss(outputs["region_maps"], outputs["coarse_region_maps"])
            values["refinement_consistency"] = refinement
            total = total + loss_config["refinement_consistency"]["weight"] * refinement

        if loss_config["sparsity"]["enabled"]:
            sparse = sparsity_loss(outputs["region_maps"])
            values["sparsity"] = sparse
            total = total + loss_config["sparsity"]["weight"] * sparse

        if loss_config["diversity"]["enabled"]:
            diverse = diversity_loss(outputs["region_maps"])
            values["diversity"] = diverse
            total = total + loss_config["diversity"]["weight"] * diverse

        if loss_config["presence"]["enabled"]:
            present = presence_loss(outputs["region_logits"], targets, threshold=loss_config["presence"]["threshold"])
            values["presence"] = present
            total = total + loss_config["presence"]["weight"] * present

    reasoning_logits = outputs.get("reasoning_emotion_logits")
    if reasoning_logits is not None:
        alignment_cfg = loss_config.get("reasoning_alignment", {"enabled": True, "weight": 0.2})
        if alignment_cfg.get("enabled", True):
            alignment = reasoning_alignment_loss(reasoning_logits, targets)
            values["reasoning_alignment"] = alignment
            total = total + alignment_cfg.get("weight", 0.2) * alignment

    reasoning_probs = outputs.get("reasoning_token_probs")
    if reasoning_probs is not None:
        entropy_cfg = loss_config.get("reasoning_entropy", {"enabled": True, "weight": 0.05})
        if entropy_cfg.get("enabled", True):
            entropy = reasoning_entropy_loss(reasoning_probs)
            values["reasoning_entropy"] = entropy
            total = total + entropy_cfg.get("weight", 0.05) * entropy

    reasoning_features = outputs.get("reasoning_token_features")
    evidence_context = outputs.get("evidence_context")
    if reasoning_features is not None and evidence_context is not None:
        consistency_cfg = loss_config.get("reasoning_consistency", {"enabled": True, "weight": 0.1})
        if consistency_cfg.get("enabled", True):
            consistency = reasoning_consistency_loss(reasoning_features, evidence_context)
            values["reasoning_consistency"] = consistency
            total = total + consistency_cfg.get("weight", 0.1) * consistency

    values["total"] = total
    return values
