from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from emotion_vlm import EMOTION_NAMES
from emotion_vlm.data.dataset import build_metadata
from emotion_vlm.pipeline import load_checkpoint
from emotion_vlm.rationale import reasoning_vocab_from_config, summarize_reasoning_tokens
from emotion_vlm.region import normalize_map, upsample_heatmaps
from emotion_vlm.utils import ensure_dir, save_json
from emotion_vlm.visualize import save_heatmap_overlay


def _select_samples(samples, num_per_category: int, seed: int, categories: set[str] | None):
    grouped = defaultdict(list)
    for sample in samples:
        key = sample.category or "uncategorized"
        if categories is not None and key not in categories:
            continue
        grouped[key].append(sample)

    rng = random.Random(seed)
    selected = []
    for category in sorted(grouped):
        group = list(grouped[category])
        rng.shuffle(group)
        selected.extend(group[:num_per_category])
    return selected


def _run_model(model, config, device, image: Image.Image):
    if config["model"]["variant"] == "image_only":
        inputs = model.processor(images=[image], return_tensors="pt")
    else:
        inputs = model.processor(
            images=[image],
            text=[config["prompts"]["global_prompt"]],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config["data"]["max_text_length"],
        )

    query_inputs = None
    if config["model"]["variant"] == "full":
        query_inputs = model.processor(
            text=config["prompts"]["emotion_queries"],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config["data"]["max_text_length"],
        )

    with torch.no_grad():
        backbone_kwargs = {
            key: value.to(device)
            for key, value in inputs.items()
            if key not in {"pixel_values", "input_ids", "attention_mask"}
        }
        outputs = model(
            pixel_values=inputs["pixel_values"].to(device),
            input_ids=None if inputs.get("input_ids") is None else inputs["input_ids"].to(device),
            attention_mask=None if inputs.get("attention_mask") is None else inputs["attention_mask"].to(device),
            backbone_kwargs=backbone_kwargs,
            query_input_ids=None if query_inputs is None else query_inputs["input_ids"].to(device),
            query_attention_mask=None
            if query_inputs is None or query_inputs.get("attention_mask") is None
            else query_inputs["attention_mask"].to(device),
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--label-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/qualitative_cases")
    parser.add_argument("--num-per-category", type=int, default=2)
    parser.add_argument("--top-k-emotions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--categories", nargs="*", default=None)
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

    samples, _ = build_metadata(args.image_dir, args.label_csv, category_config=category_cfg)
    selected = _select_samples(
        samples=samples,
        num_per_category=max(1, int(args.num_per_category)),
        seed=args.seed,
        categories=None if not args.categories else set(args.categories),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    output_dir = ensure_dir(args.output_dir)
    manifest = []

    for sample in selected:
        case_dir = ensure_dir(output_dir / f"{sample.category or 'uncategorized'}_{sample.main_id}")
        image = Image.open(sample.image_path).convert("RGB")
        image.save(case_dir / "image.png")
        outputs = _run_model(model, config, device, image)

        prediction = outputs["emotion_distribution"][0].detach().cpu()
        top_k = max(1, min(int(args.top_k_emotions), prediction.numel()))
        top_indices = torch.topk(prediction, k=top_k).indices.tolist()

        result = {
            "image_path": sample.image_path,
            "main_id": sample.main_id,
            "category": sample.category,
            "target_distribution": dict(zip(EMOTION_NAMES, sample.label)),
            "prediction_distribution": dict(zip(EMOTION_NAMES, prediction.tolist())),
            "top_emotions": [EMOTION_NAMES[index] for index in top_indices],
        }

        rationale = summarize_reasoning_tokens(
            outputs=outputs,
            emotion_names=EMOTION_NAMES,
            vocab=reasoning_vocab_from_config(config),
            top_k=config.get("explain", {}).get("rationale_top_k", 3),
        )
        if rationale is not None:
            result["rationale"] = rationale[0]

        if outputs.get("region_maps") is not None:
            heatmaps = normalize_map(upsample_heatmaps(outputs["region_maps"], image.size[::-1]))[0].cpu().numpy()
            for emotion_index in top_indices:
                emotion_name = EMOTION_NAMES[emotion_index]
                save_heatmap_overlay(
                    image,
                    heatmaps[emotion_index],
                    case_dir / f"{emotion_name}_overlay.png",
                    alpha=config["explain"]["overlay_alpha"],
                )

        save_json(result, case_dir / "result.json")
        manifest.append(result)

    save_json({"cases": manifest}, output_dir / "manifest.json")

    lines = ["# Qualitative Cases", ""]
    for item in manifest:
        lines.append(f"## {item['category']} / {item['main_id']}")
        lines.append("")
        lines.append(f"- image_path: {item['image_path']}")
        lines.append(f"- top_emotions: {', '.join(item['top_emotions'])}")
        lines.append("")
    (output_dir / "manifest.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
