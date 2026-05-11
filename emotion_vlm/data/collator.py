from __future__ import annotations

from typing import Dict, List

import torch


class EmotionCollator:
    def __init__(
        self,
        processor,
        global_prompt: str,
        emotion_queries: List[str],
        max_text_length: int,
        variant: str,
    ) -> None:
        self.processor = processor
        self.global_prompt = global_prompt
        self.emotion_queries = emotion_queries
        self.max_text_length = max_text_length
        self.variant = variant

    def __call__(self, batch: List[Dict]) -> Dict:
        images = [item["image"] for item in batch]
        labels = torch.stack([item["label"] for item in batch], dim=0)
        if self.variant == "image_only":
            model_inputs = self.processor(images=images, return_tensors="pt")
        else:
            model_inputs = self.processor(
                images=images,
                text=[self.global_prompt] * len(batch),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_text_length,
            )

        backbone_kwargs = {
            key: value
            for key, value in model_inputs.items()
            if key not in {"pixel_values", "input_ids", "attention_mask"}
        }
        outputs = {
            "pixel_values": model_inputs["pixel_values"],
            "input_ids": model_inputs.get("input_ids"),
            "attention_mask": model_inputs.get("attention_mask"),
            "backbone_kwargs": backbone_kwargs,
            "labels": labels,
            "image_paths": [item["image_path"] for item in batch],
            "image_names": [item["image_name"] for item in batch],
            "main_ids": [item["main_id"] for item in batch],
            "categories": [item.get("category") for item in batch],
            "sizes": [item["size"] for item in batch],
        }

        if self.variant == "full":
            query_inputs = self.processor(
                text=self.emotion_queries,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_text_length,
            )
            outputs["query_input_ids"] = query_inputs["input_ids"]
            outputs["query_attention_mask"] = query_inputs.get("attention_mask")
        else:
            outputs["query_input_ids"] = None
            outputs["query_attention_mask"] = None

        return outputs
