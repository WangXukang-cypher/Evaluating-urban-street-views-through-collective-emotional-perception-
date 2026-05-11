from __future__ import annotations

import argparse

import torch

from emotion_vlm.engine import evaluate_distribution
from emotion_vlm.evaluation import evaluate_region_metrics
from emotion_vlm.metrics import compute_grouped_distribution_metrics
from emotion_vlm.pipeline import build_dataloaders, load_checkpoint
from emotion_vlm.reporting import write_metrics_markdown
from emotion_vlm.utils import ensure_dir, save_json


def _group_region_metrics(records: list[dict], group_key: str = "category") -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for record in records:
        group = record.get(group_key)
        if group is None:
            continue
        bucket = grouped.setdefault(
            group,
            {"deletion_score": [], "keep_only_score": [], "stability_score": []},
        )
        faithfulness = record["faithfulness"]
        for metric_name in bucket:
            bucket[metric_name].append(float(faithfulness[metric_name]))
    outputs = {}
    for group, values in grouped.items():
        outputs[group] = {
            metric_name: sum(metric_values) / max(len(metric_values), 1)
            for metric_name, metric_values in values.items()
        }
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    output_dir = ensure_dir(args.output_dir or config["output"]["dir"])
    dataloaders, data_info = build_dataloaders(config, model.processor)

    distribution_metrics, records = evaluate_distribution(model, dataloaders[args.split], device, config["loss"])
    region_metrics, region_records = evaluate_region_metrics(
        model,
        dataloaders[args.split],
        device,
        deletion_fraction=config["explain"]["deletion_fraction"],
    )
    save_json(data_info, output_dir / "eval_data_info.json")
    save_json({"distribution": distribution_metrics, "region": region_metrics}, output_dir / f"{args.split}_metrics.json")
    save_json({"records": records}, output_dir / f"{args.split}_predictions.json")
    save_json({"records": region_records}, output_dir / f"{args.split}_region.json")
    grouped_distribution = compute_grouped_distribution_metrics(records)
    grouped_region = _group_region_metrics(region_records)
    if grouped_distribution or grouped_region:
        save_json(
            {"distribution": grouped_distribution, "region": grouped_region},
            output_dir / f"{args.split}_metrics_by_category.json",
        )
    write_metrics_markdown(
        output_dir / f"{args.split}_report.md",
        {"Distribution": distribution_metrics, "Region": region_metrics},
    )


if __name__ == "__main__":
    main()
