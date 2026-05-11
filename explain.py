from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import torch
from PIL import Image

from emotion_vlm import EMOTION_NAMES
from emotion_vlm.faithfulness import deletion_keep_masks
from emotion_vlm.pipeline import load_checkpoint
from emotion_vlm.rationale import reasoning_vocab_from_config, summarize_reasoning_tokens
from emotion_vlm.region import build_pseudo_masks, normalize_map, upsample_heatmaps
from emotion_vlm.utils import ensure_dir, save_json
from emotion_vlm.visualize import save_binary_mask, save_heatmap, save_heatmap_overlay


def iter_images(path: str) -> List[Path]:
    target = Path(path)
    if target.is_file():
        return [target]
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(item for item in target.rglob("*") if item.is_file() and item.suffix.lower() in extensions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True, help="single image path or directory")
    parser.add_argument("--emotion", type=str, default=None, help="emotion name or index")
    parser.add_argument("--output-dir", type=str, default="outputs/explain")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    output_dir = ensure_dir(args.output_dir)
    images = iter_images(args.image)

    selected_indices = parse_emotion_selection(args.emotion)
    if selected_indices is None:
        selected_indices = list(range(len(EMOTION_NAMES)))

    for image_path in images:
        image = Image.open(image_path).convert("RGB")
        stem_dir = ensure_dir(output_dir / Path(image_path).stem)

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

        prediction = outputs["emotion_distribution"][0].cpu().tolist()
        result = {"image": str(image_path), "prediction": dict(zip(EMOTION_NAMES, prediction))}
        rationale = summarize_reasoning_tokens(
            outputs=outputs,
            emotion_names=EMOTION_NAMES,
            vocab=reasoning_vocab_from_config(config),
            top_k=config.get("explain", {}).get("rationale_top_k", 3),
        )
        if rationale is not None:
            result["rationale"] = rationale[0]

        if outputs.get("region_maps") is not None:
            heatmaps = normalize_map(upsample_heatmaps(outputs["region_maps"], image.size[::-1]))[0:1]
            masks = build_pseudo_masks(heatmaps, config["explain"]["threshold"])[0]
            delete_mask, _ = deletion_keep_masks(heatmaps[:, selected_indices], config["explain"]["deletion_fraction"])
            result["deletion_fraction"] = config["explain"]["deletion_fraction"]

            for local_idx, emotion_idx in enumerate(selected_indices):
                emotion_name = EMOTION_NAMES[emotion_idx]
                heatmap = heatmaps[0, emotion_idx].cpu().numpy()
                mask = masks[emotion_idx].cpu().numpy()
                delete_region = delete_mask[0, local_idx].cpu().numpy()
                save_heatmap(heatmap, stem_dir / f"{emotion_name}_heatmap.png")
                save_heatmap_overlay(image, heatmap, stem_dir / f"{emotion_name}_overlay.png", alpha=config["explain"]["overlay_alpha"])
                save_binary_mask(mask, stem_dir / f"{emotion_name}_mask.png")
                save_binary_mask(delete_region, stem_dir / f"{emotion_name}_deletion_mask.png")

        save_json(result, stem_dir / "result.json")


def parse_emotion_selection(emotion: str | None) -> List[int] | None:
    if emotion is None:
        return None
    if emotion.isdigit():
        return [int(emotion)]
    if emotion not in EMOTION_NAMES:
        raise ValueError(f"Unknown emotion: {emotion}")
    return [EMOTION_NAMES.index(emotion)]


if __name__ == "__main__":
    main()
