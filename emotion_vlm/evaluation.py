from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from emotion_vlm.engine import _move_batch_to_device
from emotion_vlm.faithfulness import compute_faithfulness_scores


@torch.no_grad()
def evaluate_region_metrics(model, dataloader: DataLoader, device: torch.device, deletion_fraction: float) -> Tuple[Dict[str, float], List[Dict]]:
    model.eval()
    all_scores = {"deletion_score": 0.0, "keep_only_score": 0.0, "stability_score": 0.0}
    count = 0
    records: List[Dict] = []

    for batch in tqdm(dataloader, desc="region-eval", leave=False):
        batch = _move_batch_to_device(batch, device)
        outputs = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            backbone_kwargs=batch.get("backbone_kwargs"),
            query_input_ids=batch.get("query_input_ids"),
            query_attention_mask=batch.get("query_attention_mask"),
        )
        batch_scores = compute_faithfulness_scores(model, batch, outputs, fraction=deletion_fraction)
        for key in all_scores:
            all_scores[key] += float(batch_scores[key].sum().item())
        count += outputs["emotion_distribution"].size(0)

        predicted = outputs["emotion_distribution"].cpu()
        for index in range(predicted.size(0)):
            records.append(
                {
                    "image_name": batch["image_names"][index],
                    "main_id": batch["main_ids"][index],
                    "category": batch["categories"][index],
                    "prediction": predicted[index].tolist(),
                    "faithfulness": {
                        key: float(batch_scores[key][index].item())
                        for key in batch_scores
                    },
                }
            )

    return {key: value / max(count, 1) for key, value in all_scores.items()}, records
