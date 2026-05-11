from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def js_divergence(predictions: torch.Tensor, targets: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    predictions = predictions.clamp_min(eps)
    targets = targets.clamp_min(eps)
    mixture = 0.5 * (predictions + targets)
    kl_pm = (predictions * (predictions.log() - mixture.log())).sum(dim=-1)
    kl_tm = (targets * (targets.log() - mixture.log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_tm)


def compute_distribution_metrics(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    predictions = torch.softmax(logits, dim=-1)
    return compute_distribution_metrics_from_probs(predictions, targets)


def compute_distribution_metrics_from_probs(predictions: torch.Tensor, targets: torch.Tensor, eps: float = 1e-8) -> Dict[str, float]:
    predictions = predictions.clamp_min(eps)
    targets = targets.clamp_min(eps)
    kl = F.kl_div(predictions.log(), targets, reduction="none").sum(dim=-1).mean()
    js = js_divergence(predictions, targets).mean()
    mse = F.mse_loss(predictions, targets)
    top1 = (predictions.argmax(dim=-1) == targets.argmax(dim=-1)).float().mean()
    return {
        "kl_divergence": float(kl.item()),
        "js_divergence": float(js.item()),
        "mse": float(mse.item()),
        "top1_accuracy": float(top1.item()),
    }


def compute_grouped_distribution_metrics(records: list[dict], group_key: str = "category") -> Dict[str, Dict[str, float]]:
    grouped_predictions: Dict[str, list[list[float]]] = {}
    grouped_targets: Dict[str, list[list[float]]] = {}
    for record in records:
        group = record.get(group_key)
        if group is None:
            continue
        grouped_predictions.setdefault(group, []).append(record["prediction"])
        grouped_targets.setdefault(group, []).append(record["target"])

    outputs = {}
    for group, predictions in grouped_predictions.items():
        outputs[group] = compute_distribution_metrics_from_probs(
            torch.tensor(predictions, dtype=torch.float32),
            torch.tensor(grouped_targets[group], dtype=torch.float32),
        )
    return outputs
