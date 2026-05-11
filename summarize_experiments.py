from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from emotion_vlm.config import load_config
from emotion_vlm.utils import load_json


def _build_output_dir(root: str | None, name: str, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    if root:
        return Path(root) / name
    return Path("outputs") / name


def _format_float(value) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _table(headers: List[str], rows: List[List[str]]) -> str:
    if not rows:
        return "_No finished experiments found._\n"
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, sep, *body]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=str, required=True)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    plan = load_config(args.plan)
    global_cfg = plan.get("global", {})
    split = args.split or str(global_cfg.get("eval_split", "test"))
    output_root = global_cfg.get("output_root")
    summary_output = Path(args.output or (Path(output_root or "outputs") / f"summary_{split}.md"))
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    overall_rows: List[List[str]] = []
    per_category_distribution: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_category_region: Dict[str, Dict[str, Dict[str, float]]] = {}

    for experiment in plan.get("experiments", []):
        name = str(experiment["name"])
        output_dir = _build_output_dir(output_root, name, experiment.get("output_dir"))
        metrics_path = output_dir / f"{split}_metrics.json"
        category_path = output_dir / f"{split}_metrics_by_category.json"
        if not metrics_path.exists():
            continue

        metrics = load_json(metrics_path)
        distribution = metrics.get("distribution", {})
        region = metrics.get("region", {})
        overall_rows.append(
            [
                name,
                _format_float(distribution.get("kl_divergence", "n/a")),
                _format_float(distribution.get("js_divergence", "n/a")),
                _format_float(distribution.get("mse", "n/a")),
                _format_float(distribution.get("top1_accuracy", "n/a")),
                _format_float(region.get("deletion_score", "n/a")),
                _format_float(region.get("keep_only_score", "n/a")),
                _format_float(region.get("stability_score", "n/a")),
            ]
        )

        if category_path.exists():
            category_metrics = load_json(category_path)
            for category, values in category_metrics.get("distribution", {}).items():
                per_category_distribution.setdefault(category, {})[name] = values
            for category, values in category_metrics.get("region", {}).items():
                per_category_region.setdefault(category, {})[name] = values

    lines = ["# Experiment Summary", "", "## Overall Metrics", ""]
    lines.append(
        _table(
            ["Experiment", "KL", "JS", "MSE", "Top1", "Deletion", "KeepOnly", "Stability"],
            overall_rows,
        ).rstrip()
    )

    if per_category_distribution:
        lines.extend(["", "## Per-Category Distribution Metrics", ""])
        for category in sorted(per_category_distribution):
            rows = []
            for name, values in sorted(per_category_distribution[category].items()):
                rows.append(
                    [
                        name,
                        _format_float(values.get("kl_divergence", "n/a")),
                        _format_float(values.get("js_divergence", "n/a")),
                        _format_float(values.get("mse", "n/a")),
                        _format_float(values.get("top1_accuracy", "n/a")),
                    ]
                )
            lines.append(f"### {category}")
            lines.append("")
            lines.append(_table(["Experiment", "KL", "JS", "MSE", "Top1"], rows).rstrip())
            lines.append("")

    if per_category_region:
        lines.extend(["", "## Per-Category Faithfulness Metrics", ""])
        for category in sorted(per_category_region):
            rows = []
            for name, values in sorted(per_category_region[category].items()):
                rows.append(
                    [
                        name,
                        _format_float(values.get("deletion_score", "n/a")),
                        _format_float(values.get("keep_only_score", "n/a")),
                        _format_float(values.get("stability_score", "n/a")),
                    ]
                )
            lines.append(f"### {category}")
            lines.append("")
            lines.append(_table(["Experiment", "Deletion", "KeepOnly", "Stability"], rows).rstrip())
            lines.append("")

    summary_output.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"[saved] {summary_output}")


if __name__ == "__main__":
    main()
