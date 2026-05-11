from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from emotion_vlm.data import build_datasets, build_group_kfold_splits, build_group_splits, build_metadata
from emotion_vlm.data.collator import EmotionCollator
from emotion_vlm.data.splits import build_leave_one_category_out_split
from emotion_vlm.models import EmotionVLM
from emotion_vlm.models.emotion_vlm import freeze_backbone, maybe_enable_lora
from emotion_vlm.utils import ensure_dir, save_json


def build_model(config: Dict, device: torch.device) -> EmotionVLM:
    model = EmotionVLM(config)
    model = maybe_enable_lora(model, config["model"]["lora"])
    freeze_backbone(
        model,
        freeze=config["model"]["freeze_backbone"],
        trainable_keywords=config["model"].get("trainable_keywords", []),
    )
    return model.to(device)


def build_dataloaders(
    config: Dict,
    processor,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[Dict[str, DataLoader], Dict]:
    metadata, anomalies = build_metadata(
        config["data"]["image_dir"],
        config["data"]["label_csv"],
        category_config=config["data"].get("category"),
    )
    metadata = _apply_category_filter(metadata, config["data"].get("category_filter"))
    main_ids = [sample.main_id for sample in metadata]
    categories = [sample.category for sample in metadata]
    split_cfg = config["data"]["split"]
    split_strategy = str(split_cfg.get("strategy", "group_random"))

    if split_strategy == "leave_one_category_out":
        train_indices, val_indices, test_indices = build_leave_one_category_out_split(
            main_ids,
            categories,
            held_out_category=split_cfg["held_out_category"],
            seed=config["seed"],
            val_ratio=split_cfg["val_ratio"],
        )
    elif split_cfg["num_folds"] > 1:
        folds = build_group_kfold_splits(main_ids, num_folds=split_cfg["num_folds"], seed=config["seed"])
        train_indices, val_indices, test_indices = folds[split_cfg["fold_index"]]
    else:
        train_indices, val_indices, test_indices = build_group_splits(
            main_ids,
            seed=config["seed"],
            val_ratio=split_cfg["val_ratio"],
            test_ratio=split_cfg["test_ratio"],
        )

    train_set, val_set, test_set = build_datasets(metadata, train_indices, val_indices, test_indices)
    collator = EmotionCollator(
        processor=processor,
        global_prompt=config["prompts"]["global_prompt"],
        emotion_queries=config["prompts"]["emotion_queries"],
        max_text_length=config["data"]["max_text_length"],
        variant=config["model"]["variant"],
    )
    train_sampler = None
    if distributed:
        train_sampler = DistributedSampler(
            train_set,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )

    dataloaders = {
        "train": DataLoader(
            train_set,
            batch_size=config["data"]["batch_size"],
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=config["data"]["num_workers"],
            collate_fn=collator,
        ),
        "val": DataLoader(
            val_set,
            batch_size=config["data"]["batch_size"],
            shuffle=False,
            num_workers=config["data"]["num_workers"],
            collate_fn=collator,
        ),
        "test": DataLoader(
            test_set,
            batch_size=config["data"]["batch_size"],
            shuffle=False,
            num_workers=config["data"]["num_workers"],
            collate_fn=collator,
        ),
    }
    info = {
        "num_samples": len(metadata),
        "num_train": len(train_set),
        "num_val": len(val_set),
        "num_test": len(test_set),
        "split_strategy": split_strategy,
        "held_out_category": split_cfg.get("held_out_category"),
        "category_filter": config["data"].get("category_filter"),
        "anomalies": anomalies,
        "category_counts": dict(Counter(sample.category for sample in metadata if sample.category is not None)),
    }
    return dataloaders, info


def _apply_category_filter(metadata, filter_cfg: Dict | None):
    if not filter_cfg:
        return metadata
    include = filter_cfg.get("include")
    exclude = filter_cfg.get("exclude")
    include_set = None if not include else {str(item) for item in include}
    exclude_set = set() if not exclude else {str(item) for item in exclude}

    filtered = []
    for sample in metadata:
        category = sample.category
        if include_set is not None and category not in include_set:
            continue
        if category in exclude_set:
            continue
        filtered.append(sample)
    if not filtered:
        raise ValueError(f"Category filter produced an empty dataset: {filter_cfg}")
    return filtered


def build_optimizer(config: Dict, model: EmotionVLM):
    optimizer_cfg = config["train"].get("optimizer", {})
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config["train"]["lr"],
        weight_decay=config["train"]["weight_decay"],
        foreach=bool(optimizer_cfg.get("foreach", False)),
    )

    scheduler_cfg = config["train"]["scheduler"]
    if scheduler_cfg["type"] == "none":
        return optimizer, None
    return optimizer, WarmupCosineScheduler(
        optimizer=optimizer,
        total_steps=config["train"].get("total_steps", 1),
        warmup_ratio=scheduler_cfg["warmup_ratio"],
    )


def save_checkpoint(path: str | Path, model: EmotionVLM, config: Dict, epoch: int, metrics: Dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state_model = model.module if hasattr(model, "module") else model
    torch.save(
        {
            "model_state": state_model.state_dict(),
            "config": config,
            "epoch": epoch,
            "metrics": metrics,
        },
        target,
    )


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[EmotionVLM, Dict]:
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint["config"]
    model = build_model(config, device)
    state_dict = checkpoint["model_state"]
    try:
        model.load_state_dict(state_dict, strict=False)
    except RuntimeError:
        normalized = {}
        for key, value in state_dict.items():
            if key.startswith("module."):
                normalized[key[len("module."):]] = value
            else:
                normalized[key] = value
        model.load_state_dict(normalized, strict=False)
    return model, checkpoint


class WarmupCosineScheduler:
    def __init__(self, optimizer, total_steps: int, warmup_ratio: float) -> None:
        self.optimizer = optimizer
        self.total_steps = max(int(total_steps), 1)
        self.warmup_steps = int(self.total_steps * warmup_ratio)
        self.current_step = 0
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

    def step(self) -> None:
        self.current_step += 1
        scale = self._scale(self.current_step)
        for base_lr, param_group in zip(self.base_lrs, self.optimizer.param_groups):
            param_group["lr"] = base_lr * scale

    def _scale(self, step: int) -> float:
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return step / max(self.warmup_steps, 1)
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def save_run_metadata(output_dir: str | Path, info: Dict) -> None:
    target = ensure_dir(output_dir)
    save_json(info, target / "data_info.json")
