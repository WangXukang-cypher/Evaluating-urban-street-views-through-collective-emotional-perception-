from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from emotion_vlm.losses import compute_losses
from emotion_vlm.metrics import compute_distribution_metrics
from emotion_vlm.rl import policy_gradient_loss


def train_one_epoch(
    model,
    dataloader: DataLoader,
    optimizer,
    scheduler,
    device: torch.device,
    loss_config: Dict,
    rl_config: Optional[Dict] = None,
    grad_clip: Optional[float] = None,
    supervised_scale: float = 1.0,
    rl_weight: Optional[float] = None,
    grad_accum_steps: int = 1,
) -> Dict[str, float]:
    model.train()
    running: Dict[str, float] = {}
    total_steps = 0
    grad_accum_steps = max(int(grad_accum_steps), 1)
    optimizer.zero_grad(set_to_none=True)

    for batch_index, batch in enumerate(tqdm(dataloader, desc="train", leave=False), start=1):
        batch = _move_batch_to_device(batch, device)
        outputs = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            backbone_kwargs=batch.get("backbone_kwargs"),
            query_input_ids=batch.get("query_input_ids"),
            query_attention_mask=batch.get("query_attention_mask"),
        )
        losses = compute_losses(outputs, batch["labels"], loss_config)
        losses["supervised_total"] = losses["total"] * float(supervised_scale)
        if rl_config and rl_config.get("enabled") and outputs.get("selector_log_probs") is not None:
            rl_losses = policy_gradient_loss(
                outputs,
                batch["labels"],
                entropy_weight=rl_config["entropy_weight"],
                reward_weights=rl_config.get("reward"),
            )
            losses.update(rl_losses)
            applied_rl_weight = rl_config.get("weight") if rl_weight is None else rl_weight
            losses["total"] = losses["supervised_total"] + applied_rl_weight * rl_losses["policy_loss"]
        else:
            losses["total"] = losses["supervised_total"]

        (losses["total"] / grad_accum_steps).backward()
        should_step = (batch_index % grad_accum_steps == 0) or (batch_index == len(dataloader))
        if should_step:
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total_steps += 1

        for name, value in losses.items():
            running[name] = running.get(name, 0.0) + float(value.item())

    num_batches = max(len(dataloader), 1)
    averaged = {name: value / num_batches for name, value in running.items()}
    averaged["optimizer_steps"] = float(total_steps)
    return averaged


@torch.no_grad()
def evaluate_distribution(model, dataloader: DataLoader, device: torch.device, loss_config: Dict) -> Tuple[Dict[str, float], List[Dict]]:
    model.eval()
    all_logits = []
    all_targets = []
    records: List[Dict] = []
    running_loss = 0.0
    steps = 0

    for batch in tqdm(dataloader, desc="eval", leave=False):
        batch = _move_batch_to_device(batch, device)
        outputs = model(
            pixel_values=batch["pixel_values"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            backbone_kwargs=batch.get("backbone_kwargs"),
            query_input_ids=batch.get("query_input_ids"),
            query_attention_mask=batch.get("query_attention_mask"),
        )
        losses = compute_losses(outputs, batch["labels"], loss_config)
        running_loss += float(losses["total"].item())
        steps += 1
        all_logits.append(outputs["emotion_logits"].cpu())
        all_targets.append(batch["labels"].cpu())

        distributions = outputs["emotion_distribution"].cpu()
        for index in range(distributions.size(0)):
            records.append(
                {
                    "image_path": batch["image_paths"][index],
                    "image_name": batch["image_names"][index],
                    "main_id": batch["main_ids"][index],
                    "category": batch["categories"][index],
                    "prediction": distributions[index].tolist(),
                    "target": batch["labels"][index].cpu().tolist(),
                }
            )

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    metrics = compute_distribution_metrics(logits, targets)
    metrics["loss"] = running_loss / max(steps, 1)
    return metrics, records


def _move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    return _move_to_device(batch, device)


def _move_to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value
