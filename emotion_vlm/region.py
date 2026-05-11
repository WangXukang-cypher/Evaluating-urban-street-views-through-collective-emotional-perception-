from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def upsample_heatmaps(region_maps: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    return F.interpolate(region_maps, size=image_size, mode="bilinear", align_corners=False)


def normalize_map(heatmap: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    min_value = heatmap.amin(dim=(-2, -1), keepdim=True)
    max_value = heatmap.amax(dim=(-2, -1), keepdim=True)
    return (heatmap - min_value) / (max_value - min_value + eps)


def heatmap_to_mask(heatmap: np.ndarray, method: str, value: float) -> np.ndarray:
    if method == "fixed":
        threshold = value
    elif method == "percentile":
        threshold = float(np.percentile(heatmap, value))
    elif method == "otsu":
        threshold = otsu_threshold(heatmap)
    else:
        raise ValueError(f"Unsupported threshold method: {method}")
    return (heatmap >= threshold).astype(np.uint8)


def otsu_threshold(heatmap: np.ndarray) -> float:
    values = np.clip(heatmap.astype(np.float32), 0.0, 1.0).ravel()
    hist, bin_edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * bin_edges[:-1]) / np.maximum(weight1, 1e-8)
    mean2 = (np.cumsum((hist * bin_edges[:-1])[::-1]) / np.maximum(weight2[::-1], 1e-8))[::-1]
    variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    index = int(np.argmax(variance))
    return float(bin_edges[index])


def build_pseudo_masks(region_maps: torch.Tensor, threshold_cfg: Dict) -> torch.Tensor:
    outputs = []
    normalized = normalize_map(region_maps).detach().cpu().numpy()
    for batch_map in normalized:
        query_masks = []
        for query_map in batch_map:
            query_masks.append(
                heatmap_to_mask(
                    query_map,
                    method=threshold_cfg["method"],
                    value=threshold_cfg["value"],
                )
            )
        outputs.append(np.stack(query_masks, axis=0))
    return torch.from_numpy(np.stack(outputs, axis=0)).float()


def sam_refine_placeholder(mask: np.ndarray, image: np.ndarray) -> np.ndarray:
    return mask

