from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from emotion_vlm import EMOTION_NAMES
from emotion_vlm.pipeline import load_checkpoint
from emotion_vlm.rationale import reasoning_vocab_from_config, summarize_reasoning_tokens
from emotion_vlm.region import normalize_map, upsample_heatmaps
from emotion_vlm.utils import ensure_dir, save_json
from emotion_vlm.visualize import save_heatmap, save_heatmap_overlay


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/inference")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    output_dir = ensure_dir(args.output_dir)

    image = Image.open(args.image).convert("RGB")
    if config["model"]["variant"] == "image_only":
        model_inputs = model.processor(images=[image], return_tensors="pt")
    else:
        model_inputs = model.processor(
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
            for key, value in model_inputs.items()
            if key not in {"pixel_values", "input_ids", "attention_mask"}
        }
        outputs = model(
            pixel_values=model_inputs["pixel_values"].to(device),
            input_ids=None if model_inputs.get("input_ids") is None else model_inputs["input_ids"].to(device),
            attention_mask=None if model_inputs.get("attention_mask") is None else model_inputs["attention_mask"].to(device),
            backbone_kwargs=backbone_kwargs,
            query_input_ids=None if query_inputs is None else query_inputs["input_ids"].to(device),
            query_attention_mask=None
            if query_inputs is None or query_inputs.get("attention_mask") is None
            else query_inputs["attention_mask"].to(device),
        )

    distribution = outputs["emotion_distribution"][0].cpu().tolist()
    result = {"image": args.image, "distribution": dict(zip(EMOTION_NAMES, distribution))}
    rationale = summarize_reasoning_tokens(
        outputs=outputs,
        emotion_names=EMOTION_NAMES,
        vocab=reasoning_vocab_from_config(config),
        top_k=config.get("explain", {}).get("rationale_top_k", 3),
    )
    if rationale is not None:
        result["rationale"] = rationale[0]
    save_json(result, Path(output_dir) / "prediction.json")

    if outputs.get("region_maps") is not None:
        heatmaps = normalize_map(upsample_heatmaps(outputs["region_maps"], image.size[::-1]))[0].cpu().numpy()
        for emotion_name, heatmap in zip(EMOTION_NAMES, heatmaps):
            suffix = emotion_name
            save_heatmap(heatmap, Path(output_dir) / f"{suffix}_heatmap.png")
            save_heatmap_overlay(image, heatmap, Path(output_dir) / f"{suffix}_overlay.png", alpha=config["explain"]["overlay_alpha"])


if __name__ == "__main__":
    main()
