from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from emotion_vlm.config import deep_update, load_config, save_config
from emotion_vlm.engine import evaluate_distribution, train_one_epoch
from emotion_vlm.evaluation import evaluate_region_metrics
from emotion_vlm.pipeline import build_dataloaders, build_model, build_optimizer, save_checkpoint, save_run_metadata
from emotion_vlm.reporting import write_metrics_markdown
from emotion_vlm.utils import ensure_dir, parse_overrides, save_json, set_seed


def _reduce_metrics(metrics: dict[str, float], device: torch.device) -> dict[str, float]:
    if not dist.is_available() or not dist.is_initialized():
        return metrics
    reduced = {}
    world_size = dist.get_world_size()
    for key, value in metrics.items():
        tensor = torch.tensor(float(value), device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        reduced[key] = float((tensor / world_size).item())
    return reduced


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    config = load_config(args.config)
    if args.override:
        config = deep_update(config, parse_overrides(args.override))

    output_dir = ensure_dir(config["output"]["dir"])
    set_seed(config["seed"])

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed training requires CUDA.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_main_process = rank == 0
    model = build_model(config, device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
    core_model = model.module if hasattr(model, "module") else model
    dataloaders, data_info = build_dataloaders(
        config,
        core_model.processor,
        distributed=distributed,
        rank=rank,
        world_size=world_size,
    )
    if is_main_process:
        save_run_metadata(output_dir, data_info)
    multi_gpu_cfg = config["train"].get("multi_gpu", {})
    data_parallel_enabled = bool(multi_gpu_cfg.get("enabled", True))
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    backbone_type = str(config.get("model", {}).get("backbone", {}).get("type", "")).lower()
    if (not distributed) and data_parallel_enabled and num_gpus > 1:
        if backbone_type == "auto":
            print(
                "[train] Detected backbone.type=auto with multi-GPU. "
                "Skip DataParallel due to packed visual-token incompatibility; use torchrun DDP instead."
            )
        else:
            print(f"[train] DataParallel enabled on {num_gpus} GPUs.")
            model = torch.nn.DataParallel(model)
    if distributed and is_main_process:
        print(f"[train] DDP enabled on {world_size} GPUs (local_rank={local_rank}).")

    base_epochs = int(config["train"]["epochs"])
    rl_config = config.get("rl") or {}
    stage2_epochs = int(rl_config.get("stage2_epochs", 0)) if rl_config.get("enabled") else 0
    total_epochs = base_epochs + stage2_epochs
    total_steps = len(dataloaders["train"]) * total_epochs
    config["train"]["total_steps"] = total_steps
    config["train"]["total_epochs"] = total_epochs
    config["train"]["stage2_epochs"] = stage2_epochs
    if is_main_process:
        save_config(config, output_dir / "resolved_config.yaml")
    optimizer, scheduler = build_optimizer(config, model)

    best_metric = float("inf")
    best_record = None
    history = []
    for epoch in range(1, total_epochs + 1):
        train_sampler = getattr(dataloaders["train"], "sampler", None)
        if distributed and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)
        in_stage2 = epoch > base_epochs
        stage_name = "rl_finetune" if in_stage2 else "supervised"
        supervised_scale = float(rl_config.get("stage2_supervised_scale", 1.0)) if in_stage2 else 1.0
        rl_weight = (
            float(rl_config.get("stage2_weight", rl_config.get("weight", 0.1)))
            if in_stage2
            else float(rl_config.get("weight", 0.1))
        )
        train_metrics = train_one_epoch(
            model,
            dataloaders["train"],
            optimizer,
            scheduler,
            device,
            config["loss"],
            rl_config=config.get("rl"),
            grad_clip=config["train"]["grad_clip"],
            supervised_scale=supervised_scale,
            rl_weight=rl_weight,
            grad_accum_steps=config["train"].get("grad_accum_steps", 1),
        )
        train_metrics = _reduce_metrics(train_metrics, device)
        if is_main_process:
            eval_model = model.module if hasattr(model, "module") else model
            val_metrics, _ = evaluate_distribution(eval_model, dataloaders["val"], device, config["loss"])
            region_metrics, _ = evaluate_region_metrics(
                eval_model,
                dataloaders["val"],
                device,
                deletion_fraction=config["explain"]["deletion_fraction"],
            )
        else:
            val_metrics = {}
            region_metrics = {}
        combined = {
            "epoch": epoch,
            "stage": stage_name,
            "train": train_metrics,
            "val": val_metrics,
            "region": region_metrics,
        }
        if is_main_process:
            history.append(combined)
            save_json({"history": history}, output_dir / "history.json")
            save_json(combined, output_dir / "latest_metrics.json")
            write_metrics_markdown(
                output_dir / f"epoch_{epoch:02d}.md",
                {
                    "Train": train_metrics,
                    "Validation": val_metrics,
                    "Region": region_metrics,
                },
            )
            write_metrics_markdown(
                output_dir / "latest_report.md",
                {
                    "Train": train_metrics,
                    "Validation": val_metrics,
                    "Region": region_metrics,
                },
            )
            save_checkpoint(output_dir / "last.pt", model, config, epoch, combined)

            if val_metrics["kl_divergence"] < best_metric:
                best_metric = val_metrics["kl_divergence"]
                best_record = combined
                save_checkpoint(output_dir / "best.pt", model, config, epoch, combined)
                save_json(combined, output_dir / "best_metrics.json")
                write_metrics_markdown(
                    output_dir / "best_report.md",
                    {
                        "Train": train_metrics,
                        "Validation": val_metrics,
                        "Region": region_metrics,
                    },
                )
        if distributed:
            dist.barrier()

    if is_main_process:
        save_json(
            {
                "best_epoch": None if best_record is None else best_record["epoch"],
                "best_kl_divergence": best_metric if best_record is not None else None,
                "best_record": best_record,
                "num_epochs": total_epochs,
                "base_supervised_epochs": base_epochs,
                "stage2_rl_epochs": stage2_epochs,
            },
            output_dir / "summary.json",
        )
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
