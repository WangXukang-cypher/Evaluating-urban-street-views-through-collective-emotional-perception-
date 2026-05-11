from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from emotion_vlm import EMOTION_NAMES


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk")


@dataclass
class EmotionSample:
    image_path: str
    image_name: str
    main_id: str
    label: List[float]
    category: str | None = None


def load_label_map(csv_path: str | Path) -> Dict[str, List[float]]:
    last_error = None
    for encoding in CSV_ENCODINGS:
        try:
            return _load_label_map_with_encoding(csv_path, encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to load label csv: {csv_path}")


def _load_label_map_with_encoding(csv_path: str | Path, encoding: str) -> Dict[str, List[float]]:
    label_map: Dict[str, List[float]] = {}
    with Path(csv_path).open("r", encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        id_column = _resolve_id_column(reader.fieldnames)
        for row in reader:
            image_id = str(row[id_column]).strip()
            label = [float(row[name]) for name in EMOTION_NAMES]
            total = sum(label)
            label_map[image_id] = [value / total for value in label] if total > 0 else [1.0 / len(EMOTION_NAMES)] * len(EMOTION_NAMES)
    return label_map


def _resolve_id_column(fieldnames: Sequence[str]) -> str:
    for candidate in ("图片编号", "image_id", "main_id", "id"):
        if candidate in fieldnames:
            return candidate
    raise KeyError(f"Unable to find image id column in CSV header: {list(fieldnames)}")


def load_category_map(
    path: str | Path,
    id_column: str = "main_id",
    category_column: str = "category",
) -> Dict[str, str]:
    source = Path(path)
    if source.suffix.lower() == ".json":
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            return {str(key): str(value) for key, value in payload.items()}
        if isinstance(payload, list):
            category_map: Dict[str, str] = {}
            for row in payload:
                if not isinstance(row, dict):
                    continue
                if id_column in row and category_column in row:
                    category_map[str(row[id_column]).strip()] = str(row[category_column]).strip()
            return category_map
        raise ValueError(f"Unsupported JSON category metadata format: {source}")

    last_error = None
    for encoding in CSV_ENCODINGS:
        try:
            return _load_category_map_with_encoding(source, id_column, category_column, encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to load category metadata: {source}")


def _load_category_map_with_encoding(
    source: Path,
    id_column: str,
    category_column: str,
    encoding: str,
) -> Dict[str, str]:
    category_map = {}
    with source.open("r", encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if id_column not in row or category_column not in row:
                continue
            key = str(row[id_column]).strip()
            value = str(row[category_column]).strip()
            if key and value:
                category_map[key] = value
    return category_map


def discover_images(image_dir: str | Path) -> List[Path]:
    root = Path(image_dir)
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def extract_main_id(image_name: str) -> str:
    stem = Path(image_name).stem
    return stem.split("_")[0]


def build_metadata(
    image_dir: str | Path,
    csv_path: str | Path,
    category_config: Dict | None = None,
) -> Tuple[List[EmotionSample], Dict[str, List[str]]]:
    image_root = Path(image_dir)
    label_map = load_label_map(csv_path)
    category_config = category_config or {}
    category_map = {}
    match_field = str(category_config.get("match_field", "main_id"))
    if category_config.get("path"):
        category_map = load_category_map(
            category_config["path"],
            id_column=category_config.get("id_column", "main_id"),
            category_column=category_config.get("category_column", "category"),
        )
    image_paths = discover_images(image_dir)
    anomalies = {
        "missing_label_for_image": [],
        "missing_image_for_label": [],
        "invalid_images": [],
        "missing_category_for_image": [],
    }

    samples: List[EmotionSample] = []
    seen_ids = set()
    for path in image_paths:
        main_id = extract_main_id(path.name)
        if main_id not in label_map:
            anomalies["missing_label_for_image"].append(path.name)
            continue
        seen_ids.add(main_id)
        category = None
        if category_map:
            lookup_values = {
                "main_id": main_id,
                "image_name": path.name,
                "image_stem": path.stem,
            }
            category = category_map.get(str(lookup_values.get(match_field, main_id)))
            if category is None:
                anomalies["missing_category_for_image"].append(path.name)
        elif path.parent != image_root:
            category = path.parent.name

        samples.append(
            EmotionSample(
                image_path=str(path),
                image_name=path.name,
                main_id=main_id,
                label=label_map[main_id],
                category=category,
            )
        )

    for image_id in sorted(label_map):
        if image_id not in seen_ids:
            anomalies["missing_image_for_label"].append(image_id)

    return samples, anomalies


class EmotionDataset(Dataset):
    def __init__(self, samples: Sequence[EmotionSample]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = self.samples[index]
        try:
            image = Image.open(sample.image_path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to load image {sample.image_path}") from exc

        return {
            "image": image,
            "image_path": sample.image_path,
            "image_name": sample.image_name,
            "main_id": sample.main_id,
            "category": sample.category,
            "label": torch.tensor(sample.label, dtype=torch.float32),
            "label_np": np.asarray(sample.label, dtype=np.float32),
            "size": image.size[::-1],
        }


def build_datasets(
    metadata: Sequence[EmotionSample],
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    test_indices: Sequence[int],
) -> Tuple[EmotionDataset, EmotionDataset, EmotionDataset]:
    train_set = EmotionDataset([metadata[index] for index in train_indices])
    val_set = EmotionDataset([metadata[index] for index in val_indices])
    test_set = EmotionDataset([metadata[index] for index in test_indices])
    return train_set, val_set, test_set
