from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from emotion_vlm import EMOTION_NAMES
from emotion_vlm.pipeline import load_checkpoint
from emotion_vlm.rationale import reasoning_vocab_from_config, summarize_reasoning_tokens
from emotion_vlm.region import normalize_map, upsample_heatmaps
from emotion_vlm.visualize import apply_simple_colormap


EMOTION_DISPLAY = ["Joy", "Trust", "Anger", "Sad", "Surp", "Fear", "Disg", "Antic"]
CATEGORY_ORDER = ["cityview", "person", "object", "lifestyle", "control"]
CATEGORY_DISPLAY = {
    "cityview": "Street Scene",
    "person": "Person",
    "object": "Object",
    "lifestyle": "Lifestyle",
    "control": "Control",
}


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def collect_image_paths(path: str | Path) -> List[Path]:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: {target}")
    if target.is_file():
        return [target]
    image_paths = sorted([item for item in target.iterdir() if item.is_file()])
    if not image_paths:
        raise FileNotFoundError(f"No images found in directory: {target}")
    return image_paths


def load_label_records(csv_path: str | Path) -> Dict[str, Dict]:
    path = Path(csv_path)
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames:
                    continue
                id_column = None
                for candidate in ("图片编号", "image_id", "main_id", "id"):
                    if candidate in reader.fieldnames:
                        id_column = candidate
                        break
                if id_column is None:
                    raise KeyError(f"Missing id column in {reader.fieldnames}")
                records = {}
                for row in reader:
                    image_id = str(row[id_column]).strip()
                    records[image_id] = {
                        "distribution": [float(row[name]) for name in EMOTION_NAMES],
                        "category": str(row.get("category", "")).strip() or None,
                    }
                return records
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Failed to read label csv: {csv_path}")


def run_model(model, config: Dict, device: torch.device, image: Image.Image):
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


def overlay_image(image: Image.Image, heatmap: np.ndarray, alpha: float) -> Image.Image:
    image_np = np.asarray(image).astype(np.float32)
    color_map = apply_simple_colormap(heatmap)
    overlay = image_np * (1.0 - alpha) + color_map * alpha
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def render_distribution_panel(
    predicted: List[float],
    target: List[float] | None,
    width: int,
    height: int,
) -> Image.Image:
    panel = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()
    title = "Predicted vs Ground Truth"
    draw.text((10, 8), title, fill="black", font=font)

    left = 42
    bottom = height - 26
    top = 28
    bar_area_h = bottom - top
    stride = (width - left - 12) / len(EMOTION_NAMES)
    bar_w = max(int(stride * 0.28), 6)

    draw.line((left, top, left, bottom), fill="black", width=1)
    draw.line((left, bottom, width - 8, bottom), fill="black", width=1)

    for tick in range(5):
        y = bottom - tick * (bar_area_h / 4)
        draw.line((left - 3, y, left, y), fill="black", width=1)
        draw.text((6, y - 6), f"{tick * 0.25:.2f}", fill="gray", font=font)

    for idx in range(len(EMOTION_NAMES)):
        center_x = left + stride * idx + stride * 0.5
        pred_h = predicted[idx] * bar_area_h
        gt_h = 0.0 if target is None else target[idx] * bar_area_h
        px1 = int(center_x - bar_w - 1)
        px2 = px1 + bar_w
        gx1 = int(center_x + 1)
        gx2 = gx1 + bar_w
        draw.rectangle((px1, bottom - pred_h, px2, bottom), fill=(55, 126, 184))
        if target is not None:
            draw.rectangle((gx1, bottom - gt_h, gx2, bottom), fill=(228, 26, 28))
        draw.text((int(center_x - 12), bottom + 4), EMOTION_DISPLAY[idx], fill="black", font=font)

    draw.rectangle((width - 116, 8, width - 108, 16), fill=(55, 126, 184))
    draw.text((width - 102, 5), "Pred", fill="black", font=font)
    if target is not None:
        draw.rectangle((width - 58, 8, width - 50, 16), fill=(228, 26, 28))
        draw.text((width - 44, 5), "GT", fill="black", font=font)
    return panel


def render_header(
    labels: List[str],
    widths: List[int],
    height: int = 28,
) -> Image.Image:
    total_width = sum(widths)
    canvas = Image.new("RGB", (total_width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    x = 0
    for label, width in zip(labels, widths):
        draw.rectangle((x, 0, x + width - 1, height - 1), outline=(180, 180, 180), width=1)
        text_w = len(label) * 6
        draw.text((x + max((width - text_w) // 2, 6), 7), label, fill="black", font=font)
        x += width
    return canvas


def render_case_row(
    category: str,
    image: Image.Image,
    predicted: List[float],
    target: List[float] | None,
    overlays: List[Image.Image],
    original_w: int,
    panel_w: int,
    overlay_w: int,
    row_h: int,
) -> Image.Image:
    label_w = 120
    widths = [label_w, original_w, panel_w] + [overlay_w] * len(overlays)
    total_width = sum(widths)
    canvas = Image.new("RGB", (total_width, row_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    x = 0
    draw.rectangle((x, 0, x + label_w - 1, row_h - 1), outline=(180, 180, 180), width=1)
    draw.text((10, row_h // 2 - 8), CATEGORY_DISPLAY.get(category, category), fill="black", font=font)
    x += label_w

    original = image.copy().resize((original_w, row_h))
    canvas.paste(original, (x, 0))
    draw.rectangle((x, 0, x + original_w - 1, row_h - 1), outline=(180, 180, 180), width=1)
    x += original_w

    dist_panel = render_distribution_panel(predicted, target, width=panel_w, height=row_h)
    canvas.paste(dist_panel, (x, 0))
    draw.rectangle((x, 0, x + panel_w - 1, row_h - 1), outline=(180, 180, 180), width=1)
    x += panel_w

    for overlay in overlays:
        resized = overlay.resize((overlay_w, row_h))
        canvas.paste(resized, (x, 0))
        draw.rectangle((x, 0, x + overlay_w - 1, row_h - 1), outline=(180, 180, 180), width=1)
        x += overlay_w

    return canvas


def sort_key(item: Dict) -> tuple[int, str]:
    category = item.get("category") or "zzz"
    try:
        index = CATEGORY_ORDER.index(category)
    except ValueError:
        index = len(CATEGORY_ORDER)
    return index, item["image_path"].name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="single checkpoint for both prediction and heatmap")
    parser.add_argument("--pred-checkpoint", type=str, default=None, help="checkpoint used for predicted distribution")
    parser.add_argument("--heatmap-checkpoint", type=str, default=None, help="checkpoint used for region heatmaps")
    parser.add_argument("--heatmap-checkpoint-map", type=str, default=None, help="json mapping category -> checkpoint")
    parser.add_argument("--image-input", type=str, default="anaphoto", help="single image path or directory")
    parser.add_argument("--label-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/anaphoto_analysis")
    parser.add_argument("--overlay-alpha", type=float, default=0.45)
    parser.add_argument("--row-height", type=int, default=150)
    parser.add_argument("--original-width", type=int, default=150)
    parser.add_argument("--distribution-width", type=int, default=430)
    parser.add_argument("--overlay-width", type=int, default=150)
    args = parser.parse_args()

    if args.checkpoint is None and args.pred_checkpoint is None and args.heatmap_checkpoint is None:
        raise ValueError("Provide --checkpoint or at least one of --pred-checkpoint / --heatmap-checkpoint.")
    if args.checkpoint is not None:
        if args.pred_checkpoint is None:
            args.pred_checkpoint = args.checkpoint
        if args.heatmap_checkpoint is None:
            args.heatmap_checkpoint = args.checkpoint
    if args.pred_checkpoint is None:
        args.pred_checkpoint = args.heatmap_checkpoint
    if args.heatmap_checkpoint is None:
        args.heatmap_checkpoint = args.pred_checkpoint

    output_dir = ensure_dir(args.output_dir)
    label_records = load_label_records(args.label_csv)
    image_paths = collect_image_paths(args.image_input)

    items = []
    for image_path in image_paths:
        source_id = image_path.stem
        if source_id not in label_records:
            raise KeyError(f"Image stem '{source_id}' was not found in label csv.")
        items.append(
            {
                "image_path": image_path,
                "source_id": source_id,
                "category": label_records[source_id]["category"],
                "target_distribution": label_records[source_id]["distribution"],
            }
        )
    items.sort(key=sort_key)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pred_model, pred_checkpoint = load_checkpoint(args.pred_checkpoint, device)
    pred_config = pred_checkpoint["config"]
    heatmap_checkpoint_map = None
    if args.heatmap_checkpoint_map is not None:
        with Path(args.heatmap_checkpoint_map).open("r", encoding="utf-8") as handle:
            heatmap_checkpoint_map = json.load(handle)
    heatmap_models: Dict[str, tuple] = {}

    def get_heatmap_model(category: str | None):
        key = category or "__default__"
        checkpoint_path = args.heatmap_checkpoint
        if heatmap_checkpoint_map is not None:
            checkpoint_path = heatmap_checkpoint_map.get(category or "", checkpoint_path)
        if checkpoint_path is None:
            checkpoint_path = args.pred_checkpoint
        resolved_key = str(checkpoint_path)
        if resolved_key not in heatmap_models:
            if Path(args.pred_checkpoint).resolve() == Path(checkpoint_path).resolve():
                heatmap_models[resolved_key] = (pred_model, pred_config)
            else:
                model, checkpoint = load_checkpoint(checkpoint_path, device)
                heatmap_models[resolved_key] = (model, checkpoint["config"])
        return heatmap_models[resolved_key], checkpoint_path

    rows = []
    manifest = []
    header = render_header(
        labels=["Category", "Image", "Pred vs GT", *EMOTION_DISPLAY],
        widths=[120, args.original_width, args.distribution_width] + [args.overlay_width] * len(EMOTION_NAMES),
    )
    rows.append(header)

    for item in items:
        image = Image.open(item["image_path"]).convert("RGB")
        pred_outputs = run_model(pred_model, pred_config, device, image)
        predicted = pred_outputs["emotion_distribution"][0].detach().cpu().tolist()

        heatmaps = None
        overlays: List[Image.Image] = []
        (heatmap_model, heatmap_config), heatmap_checkpoint_path = get_heatmap_model(item["category"])
        heatmap_outputs = pred_outputs
        if heatmap_model is not pred_model:
            heatmap_outputs = run_model(heatmap_model, heatmap_config, device, image)
        if heatmap_outputs.get("region_maps") is not None:
            heatmaps = normalize_map(upsample_heatmaps(heatmap_outputs["region_maps"], image.size[::-1]))[0].cpu().numpy()
            overlays = [
                overlay_image(image, heatmaps[index], args.overlay_alpha)
                for index in range(len(EMOTION_NAMES))
            ]

        row = render_case_row(
            category=item["category"] or "unknown",
            image=image,
            predicted=predicted,
            target=item["target_distribution"],
            overlays=overlays,
            original_w=args.original_width,
            panel_w=args.distribution_width,
            overlay_w=args.overlay_width,
            row_h=args.row_height,
        )
        row.save(output_dir / f"{item['image_path'].stem}_row.png")
        rows.append(row)

        rationale = summarize_reasoning_tokens(
            outputs=pred_outputs,
            emotion_names=EMOTION_NAMES,
            vocab=reasoning_vocab_from_config(pred_config),
            top_k=pred_config.get("explain", {}).get("rationale_top_k", 3),
        )
        record = {
            "image": item["image_path"].name,
            "source_id": item["source_id"],
            "category": item["category"],
            "prediction_checkpoint": str(args.pred_checkpoint),
            "heatmap_checkpoint": str(heatmap_checkpoint_path),
            "prediction_distribution": dict(zip(EMOTION_NAMES, predicted)),
            "target_distribution": dict(zip(EMOTION_NAMES, item["target_distribution"])),
            "abs_diff": dict(zip(EMOTION_NAMES, [abs(a - b) for a, b in zip(predicted, item["target_distribution"])])),
        }
        if rationale is not None:
            record["rationale"] = rationale[0]
        manifest.append(record)

    total_width = max(row.size[0] for row in rows)
    total_height = sum(row.size[1] for row in rows)
    canvas = Image.new("RGB", (total_width, total_height), "white")
    cursor_y = 0
    for row in rows:
        canvas.paste(row, (0, cursor_y))
        cursor_y += row.size[1]
    canvas.save(output_dir / "anaphoto_composite.png")

    with (output_dir / "anaphoto_results.json").open("w", encoding="utf-8") as handle:
        json.dump({"cases": manifest}, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
