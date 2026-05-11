from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from emotion_vlm.region import normalize_map


def deletion_keep_masks(heatmaps: torch.Tensor, fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, num_queries, height, width = heatmaps.shape
    flattened = normalize_map(heatmaps).view(batch_size, num_queries, -1)
    top_k = max(1, int(flattened.size(-1) * fraction))
    thresholds = torch.topk(flattened, k=top_k, dim=-1).values[..., -1:]
    keep = (flattened >= thresholds).float().view(batch_size, num_queries, height, width)
    delete = 1.0 - keep
    return delete, keep


def apply_mask_to_pixels(pixel_values: torch.Tensor, mask: torch.Tensor, mode: str) -> torch.Tensor:
    resized = F.interpolate(mask, size=pixel_values.shape[-2:], mode="nearest")
    if mode == "delete":
        return pixel_values * (1.0 - resized)
    if mode == "keep":
        return pixel_values * resized
    raise ValueError(f"Unsupported mask mode: {mode}")


@torch.no_grad()
def compute_faithfulness_scores(
    model,
    batch: Dict,
    outputs: Dict[str, torch.Tensor],
    fraction: float,
) -> Dict[str, torch.Tensor]:
    if outputs.get("region_maps") is None:
        zeros = batch["labels"].new_zeros(batch["labels"].size(0))
        return {"deletion_score": zeros, "keep_only_score": zeros, "stability_score": zeros}

    emotion_scores = outputs["emotion_distribution"]
    target_indices = batch["labels"].argmax(dim=-1)
    query_maps = outputs["region_maps"]
    selected_maps = query_maps[torch.arange(query_maps.size(0), device=query_maps.device), target_indices].unsqueeze(1)
    delete_mask, keep_mask = deletion_keep_masks(selected_maps, fraction=fraction)

    deleted_pixels = apply_mask_to_pixels(batch["pixel_values"], delete_mask, mode="delete")
    kept_pixels = apply_mask_to_pixels(batch["pixel_values"], keep_mask, mode="keep")

    deleted_outputs = model(
        pixel_values=deleted_pixels,
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        backbone_kwargs=batch.get("backbone_kwargs"),
        query_input_ids=batch.get("query_input_ids"),
        query_attention_mask=batch.get("query_attention_mask"),
    )
    kept_outputs = model(
        pixel_values=kept_pixels,
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        backbone_kwargs=batch.get("backbone_kwargs"),
        query_input_ids=batch.get("query_input_ids"),
        query_attention_mask=batch.get("query_attention_mask"),
    )

    original = emotion_scores.gather(1, target_indices[:, None]).squeeze(1)
    deleted = deleted_outputs["emotion_distribution"].gather(1, target_indices[:, None]).squeeze(1)
    kept = kept_outputs["emotion_distribution"].gather(1, target_indices[:, None]).squeeze(1)

    flipped_pixels = torch.flip(batch["pixel_values"], dims=[-1])
    flipped_outputs = model(
        pixel_values=flipped_pixels,
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        backbone_kwargs=batch.get("backbone_kwargs"),
        query_input_ids=batch.get("query_input_ids"),
        query_attention_mask=batch.get("query_attention_mask"),
    )
    flipped_maps = torch.flip(flipped_outputs["region_maps"], dims=[-1])
    stability = F.cosine_similarity(
        normalize_map(query_maps).flatten(start_dim=1),
        normalize_map(flipped_maps).flatten(start_dim=1),
        dim=-1,
    )

    return {
        "deletion_score": original - deleted,
        "keep_only_score": kept / original.clamp_min(1e-6),
        "stability_score": stability,
    }


@torch.no_grad()
def evaluate_faithfulness(model, batch: Dict, outputs: Dict[str, torch.Tensor], fraction: float) -> Dict[str, float]:
    scores = compute_faithfulness_scores(model, batch, outputs, fraction)
    return {
        "deletion_score": float(scores["deletion_score"].mean().item()),
        "keep_only_score": float(scores["keep_only_score"].mean().item()),
        "stability_score": float(scores["stability_score"].mean().item()),
    }
