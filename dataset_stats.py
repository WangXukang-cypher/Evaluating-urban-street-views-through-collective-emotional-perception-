from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from emotion_vlm import EMOTION_NAMES
from emotion_vlm.data.dataset import build_metadata
from emotion_vlm.utils import ensure_dir, save_json


def _mean(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return [0.0] * len(EMOTION_NAMES)
    totals = [0.0] * len(EMOTION_NAMES)
    for vector in vectors:
        for index, value in enumerate(vector):
            totals[index] += float(value)
    return [value / len(vectors) for value in totals]


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, sep, *body]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--label-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/dataset_stats")
    parser.add_argument("--category-path", type=str, default=None)
    parser.add_argument("--category-id-column", type=str, default="main_id")
    parser.add_argument("--category-column", type=str, default="category")
    parser.add_argument("--category-match-field", type=str, default="main_id")
    args = parser.parse_args()

    category_cfg = None
    if args.category_path:
        category_cfg = {
            "path": args.category_path,
            "id_column": args.category_id_column,
            "category_column": args.category_column,
            "match_field": args.category_match_field,
        }

    samples, anomalies = build_metadata(args.image_dir, args.label_csv, category_config=category_cfg)
    output_dir = ensure_dir(args.output_dir)

    category_counter = Counter()
    category_labels: dict[str, list[list[float]]] = defaultdict(list)
    uncategorized = 0
    for sample in samples:
        if sample.category is None:
            uncategorized += 1
            continue
        category_counter[sample.category] += 1
        category_labels[sample.category].append(sample.label)

    category_stats = {}
    for category, labels in sorted(category_labels.items()):
        mean_distribution = _mean(labels)
        top_index = max(range(len(mean_distribution)), key=lambda idx: mean_distribution[idx])
        category_stats[category] = {
            "count": len(labels),
            "ratio": len(labels) / max(len(samples), 1),
            "mean_distribution": dict(zip(EMOTION_NAMES, mean_distribution)),
            "dominant_emotion": EMOTION_NAMES[top_index],
        }

    payload = {
        "num_samples": len(samples),
        "num_categories": len(category_stats),
        "uncategorized": uncategorized,
        "categories": category_stats,
        "anomalies": anomalies,
    }
    save_json(payload, output_dir / "dataset_stats.json")

    rows = []
    for category, stats in category_stats.items():
        rows.append(
            [
                category,
                str(stats["count"]),
                f"{stats['ratio']:.4f}",
                stats["dominant_emotion"],
            ]
        )
    summary_lines = [
        "# Dataset Statistics",
        "",
        f"- num_samples: {len(samples)}",
        f"- num_categories: {len(category_stats)}",
        f"- uncategorized: {uncategorized}",
        "",
        "## Category Overview",
        "",
        _markdown_table(["Category", "Count", "Ratio", "Dominant Emotion"], rows).rstrip(),
        "",
    ]

    for category, stats in category_stats.items():
        summary_lines.extend([f"## {category}", ""])
        for emotion_name, value in stats["mean_distribution"].items():
            summary_lines.append(f"- {emotion_name}: {value:.6f}")
        summary_lines.append("")

    (output_dir / "dataset_stats.md").write_text("\n".join(summary_lines).strip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
