from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import warnings
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor


@dataclass
class BackboneOutput:
    image_tokens: torch.Tensor
    text_tokens: torch.Tensor
    image_global: torch.Tensor
    text_global: torch.Tensor


class BaseBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.processor = None
        self.hidden_dim = 0
        self.image_dim = 0
        self.text_dim = 0

    def encode(
        self,
        pixel_values: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        backbone_kwargs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> BackboneOutput:
        raise NotImplementedError

    def encode_text(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class ClipBackbone(BaseBackbone):
    def __init__(self, model_name: str, cache_dir: Optional[str] = None) -> None:
        super().__init__()
        self.processor = CLIPProcessor.from_pretrained(model_name, cache_dir=cache_dir)
        self.model = CLIPModel.from_pretrained(model_name, cache_dir=cache_dir)
        self.hidden_dim = self.model.config.projection_dim
        self.image_dim = self.hidden_dim
        self.text_dim = self.hidden_dim
        self.image_projector = nn.Linear(self.model.vision_model.config.hidden_size, self.hidden_dim)
        self.text_projector = nn.Linear(self.model.text_model.config.hidden_size, self.hidden_dim)

    def encode(
        self,
        pixel_values: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        backbone_kwargs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> BackboneOutput:
        vision_outputs = self.model.vision_model(pixel_values=pixel_values)
        image_tokens = self.image_projector(vision_outputs.last_hidden_state[:, 1:, :])
        image_global = self.image_projector(vision_outputs.pooler_output)

        if input_ids is None:
            batch_size = pixel_values.size(0)
            text_tokens = torch.zeros(
                batch_size,
                1,
                self.hidden_dim,
                device=pixel_values.device,
                dtype=pixel_values.dtype,
            )
            text_global = torch.zeros_like(text_tokens[:, 0, :])
        else:
            text_outputs = self.model.text_model(input_ids=input_ids, attention_mask=attention_mask)
            text_tokens = self.text_projector(text_outputs.last_hidden_state)
            text_global = self.text_projector(text_outputs.pooler_output)

        return BackboneOutput(
            image_tokens=image_tokens,
            text_tokens=text_tokens,
            image_global=image_global,
            text_global=text_global,
        )

    def encode_text(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        text_outputs = self.model.text_model(input_ids=input_ids, attention_mask=attention_mask)
        return {
            "text_tokens": self.text_projector(text_outputs.last_hidden_state),
            "text_global": self.text_projector(text_outputs.pooler_output),
        }


class GenericAutoBackbone(BaseBackbone):
    def __init__(self, model_name: str, cache_dir: Optional[str] = None, trust_remote_code: bool = True) -> None:
        super().__init__()
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
        )
        text_config = getattr(self.model.config, "text_config", self.model.config)
        vision_config = getattr(self.model.config, "vision_config", self.model.config)
        self.text_dim = getattr(text_config, "hidden_size")
        self.image_dim = getattr(vision_config, "hidden_size", self.text_dim)
        self.hidden_dim = self.text_dim
        self._warned_get_image_features_fallback = False

    def encode(
        self,
        pixel_values: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        backbone_kwargs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> BackboneOutput:
        image_tokens, image_global = self.encode_image(pixel_values, backbone_kwargs=backbone_kwargs)
        if input_ids is None:
            text_tokens = torch.zeros(
                image_global.size(0),
                1,
                self.text_dim,
                device=image_global.device,
                dtype=image_global.dtype,
            )
            text_global = text_tokens[:, 0, :]
        else:
            text_states = self.encode_text(input_ids, attention_mask)
            text_tokens = text_states["text_tokens"]
            text_global = text_states["text_global"]
        return BackboneOutput(
            image_tokens=image_tokens,
            text_tokens=text_tokens,
            image_global=image_global,
            text_global=text_global,
        )

    def encode_image(
        self,
        pixel_values: torch.Tensor,
        backbone_kwargs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        extra_kwargs = dict(backbone_kwargs or {})
        image_grid_thw = extra_kwargs.get("image_grid_thw")
        if hasattr(self.model, "get_image_features"):
            try:
                image_outputs = self.model.get_image_features(
                    pixel_values=pixel_values,
                    return_dict=True,
                    **extra_kwargs,
                )
            except (StopIteration, RuntimeError, AttributeError) as exc:
                if not self._warned_get_image_features_fallback:
                    self._warned_get_image_features_fallback = True
                    warnings.warn(
                        "get_image_features failed in GenericAutoBackbone, falling back to full forward path. "
                        f"Original error: {type(exc).__name__}: {exc}",
                        stacklevel=2,
                    )
                image_outputs = self._fallback_visual_encode(
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    extra_kwargs=extra_kwargs,
                )
        else:
            image_outputs = self.model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True,
                **extra_kwargs,
            )
        image_tokens, _ = _extract_image_tokens(image_outputs)
        image_tokens = _normalize_image_tokens(
            image_tokens=image_tokens,
            image_dim=self.image_dim,
            image_grid_thw=image_grid_thw,
        )
        image_global = image_tokens.mean(dim=1)
        return image_tokens, image_global

    def _fallback_visual_encode(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor],
        extra_kwargs: Dict[str, torch.Tensor],
    ):
        if hasattr(self.model, "visual"):
            visual = self.model.visual
            visual_outputs = None
            tried = []
            candidate_kwargs = []
            if image_grid_thw is not None:
                candidate_kwargs.extend(
                    [
                        {"grid_thw": image_grid_thw},
                        {"image_grid_thw": image_grid_thw},
                    ]
                )
            candidate_kwargs.append({})
            for kwargs in candidate_kwargs:
                try:
                    visual_outputs = visual(pixel_values, **kwargs)
                    break
                except TypeError as exc:
                    tried.append(f"{kwargs}: {exc}")
                    continue
            if visual_outputs is None:
                raise RuntimeError(
                    "Failed to call vision tower fallback. Tried kwargs: " + " | ".join(tried)
                )
            return visual_outputs

        # Final fallback: some models require input_ids in full forward.
        # Provide a minimal dummy token to avoid embedding(None) failure.
        batch_size = pixel_values.size(0) if pixel_values.dim() > 1 else 1
        input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=pixel_values.device)
        attention_mask = torch.ones_like(input_ids)
        return self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
            **extra_kwargs,
        )

    def encode_text(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        if hasattr(self.model, "language_model"):
            outputs = self.model.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        text_tokens, text_global = _extract_text_tokens(outputs, input_ids)
        return {"text_tokens": text_tokens, "text_global": text_global}


def _extract_image_tokens(outputs) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(outputs, torch.Tensor):
        if outputs.dim() == 3:
            return outputs, outputs.mean(dim=1)
        if outputs.dim() == 2:
            return outputs, outputs.mean(dim=0, keepdim=True)
    if isinstance(outputs, (list, tuple)) and outputs and isinstance(outputs[0], torch.Tensor):
        first = outputs[0]
        if first.dim() == 3:
            return first, first.mean(dim=1)
        if first.dim() == 2:
            return first, first.mean(dim=0, keepdim=True)

    for candidate in [
        getattr(outputs, "vision_model_output", None),
        getattr(outputs, "image_hidden_states", None),
        getattr(outputs, "vision_hidden_states", None),
    ]:
        if candidate is None:
            continue
        if hasattr(candidate, "last_hidden_state"):
            tokens = candidate.last_hidden_state
            return tokens[:, 1:, :], tokens[:, 0, :]
        if isinstance(candidate, (list, tuple)) and candidate:
            tokens = candidate[-1]
            return tokens[:, 1:, :], tokens[:, 0, :]
    if hasattr(outputs, "pooler_output") and hasattr(outputs, "last_hidden_state"):
        tokens = outputs.last_hidden_state
        return tokens, outputs.pooler_output
    if hasattr(outputs, "last_hidden_state"):
        tokens = outputs.last_hidden_state
        return tokens[:, 1:, :], tokens[:, 0, :]
    raise ValueError("Unable to extract image tokens from backbone output.")


def _normalize_image_tokens(
    image_tokens: torch.Tensor,
    image_dim: int,
    image_grid_thw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if image_tokens.dim() == 3:
        if image_tokens.size(-1) == image_dim:
            return image_tokens
        if image_tokens.size(1) == image_dim:
            return image_tokens.transpose(1, 2)

    if image_tokens.dim() == 2:
        if image_tokens.size(-1) == image_dim:
            return _batchify_flat_image_tokens(image_tokens, image_grid_thw)
        if image_tokens.size(0) == image_dim:
            return _batchify_flat_image_tokens(image_tokens.transpose(0, 1), image_grid_thw)

    raise ValueError(
        f"Unsupported image token shape {tuple(image_tokens.shape)} for image_dim={image_dim}."
    )


def _batchify_flat_image_tokens(
    flat_tokens: torch.Tensor,
    image_grid_thw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if image_grid_thw is None:
        return flat_tokens.unsqueeze(0)

    patch_counts = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
    if len(patch_counts) == 1:
        return flat_tokens.unsqueeze(0)

    if sum(patch_counts) != flat_tokens.size(0):
        return flat_tokens.unsqueeze(0)

    max_count = max(patch_counts)
    chunks = []
    start = 0
    for count in patch_counts:
        chunk = flat_tokens[start : start + count]
        start += count
        if count < max_count:
            padding = torch.zeros(
                max_count - count,
                chunk.size(-1),
                device=chunk.device,
                dtype=chunk.dtype,
            )
            chunk = torch.cat([chunk, padding], dim=0)
        chunks.append(chunk)
    return torch.stack(chunks, dim=0)


def _extract_text_tokens(outputs, input_ids: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if input_ids is None:
        image_global = _extract_image_tokens(outputs)[1]
        text_tokens = torch.zeros(
            image_global.size(0),
            1,
            image_global.size(-1),
            device=image_global.device,
            dtype=image_global.dtype,
        )
        return text_tokens, text_tokens[:, 0, :]

    for candidate in [
        getattr(outputs, "text_model_output", None),
        getattr(outputs, "language_model_output", None),
    ]:
        if candidate is None:
            continue
        if hasattr(candidate, "last_hidden_state"):
            tokens = candidate.last_hidden_state
            return tokens, tokens.mean(dim=1)
        if isinstance(candidate, (list, tuple)) and candidate:
            tokens = candidate[-1]
            return tokens, tokens.mean(dim=1)
    if hasattr(outputs, "hidden_states") and outputs.hidden_states:
        tokens = outputs.hidden_states[-1]
        return tokens, tokens.mean(dim=1)
    if hasattr(outputs, "last_hidden_state"):
        tokens = outputs.last_hidden_state
        return tokens, tokens.mean(dim=1)
    raise ValueError("Unable to extract text tokens from backbone output.")


def build_backbone(backbone_type: str, model_name: str, cache_dir: Optional[str] = None) -> BaseBackbone:
    lowered = backbone_type.lower()
    if lowered == "clip":
        return ClipBackbone(model_name=model_name, cache_dir=cache_dir)
    if lowered in {"auto", "qwen3_vl", "internvl", "llava"}:
        return GenericAutoBackbone(model_name=model_name, cache_dir=cache_dir)
    raise ValueError(f"Unsupported backbone_type: {backbone_type}")
