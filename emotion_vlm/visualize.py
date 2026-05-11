from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def save_heatmap_overlay(image: Image.Image, heatmap: np.ndarray, output_path: str | Path, alpha: float = 0.45) -> None:
    heatmap = np.clip(heatmap, 0.0, 1.0)
    image_np = np.asarray(image).astype(np.float32)
    color_map = apply_simple_colormap(heatmap)
    overlay = image_np * (1.0 - alpha) + color_map * alpha
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(output_path)


def save_binary_mask(mask: np.ndarray, output_path: str | Path) -> None:
    Image.fromarray((mask * 255).astype(np.uint8)).save(output_path)


def save_heatmap(heatmap: np.ndarray, output_path: str | Path) -> None:
    Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)).save(output_path)


def apply_simple_colormap(heatmap: np.ndarray) -> np.ndarray:
    red = np.clip(1.5 * heatmap, 0.0, 1.0)
    green = np.clip(1.0 - np.abs(heatmap - 0.5) * 2.0, 0.0, 1.0)
    blue = np.clip(1.2 * (1.0 - heatmap), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1) * 255.0


def resize_image(image: Image.Image, size: Tuple[int, int]) -> Image.Image:
    return image.resize((size[1], size[0]))

