from __future__ import annotations

import warnings
from typing import Dict, Optional

import torch
import torch.nn as nn

from emotion_vlm import EMOTION_NAMES
from emotion_vlm.models.backbones import build_backbone
from emotion_vlm.models.emotion_resnet import EmotionResNet
from emotion_vlm.models.fusion import ConcatMLPFusion, CrossAttentionFusion, DualStreamFusion
from emotion_vlm.models.heads import EmotionDistributionHead, QueryConditionedRegionHead
from emotion_vlm.models.reasoning import CoarseToFineReasoner


class EmotionVLM(nn.Module):
    def __init__(self, config: Dict) -> None:
        super().__init__()
        self.config = config
        self.default_emotion_queries = list(config.get("prompts", {}).get("emotion_queries", []))
        self.max_text_length = int(config.get("data", {}).get("max_text_length", 64))
        backbone_cfg = config["model"]["backbone"]
        self.variant = config["model"]["variant"]
        self.backbone = build_backbone(
            backbone_type=backbone_cfg["type"],
            model_name=backbone_cfg["name"],
            cache_dir=backbone_cfg.get("cache_dir"),
        )
        hidden_dim = config["model"]["hidden_dim"]
        image_dim = getattr(self.backbone, "image_dim", self.backbone.hidden_dim)
        text_dim = getattr(self.backbone, "text_dim", self.backbone.hidden_dim)
        self.image_proj = nn.Identity() if image_dim == hidden_dim else nn.Linear(image_dim, hidden_dim)
        self.text_proj = nn.Identity() if text_dim == hidden_dim else nn.Linear(text_dim, hidden_dim)
        detail_cfg = config["model"].get("detail_stream", {})
        self.use_detail_stream = bool(detail_cfg.get("enabled", False)) and self.variant == "full"
        self.detail_stream = None
        self.dual_stream_fusion = None
        self._warned_detail_stream_input = False
        if self.use_detail_stream:
            self.detail_stream = EmotionResNet(
                stage_channels=detail_cfg.get("stage_channels", [64, 128, 256, 512]),
                hidden_dim=hidden_dim,
                num_heads=detail_cfg.get("vertical_attention_heads", config["model"]["fusion"]["num_heads"]),
                blocks_per_stage=detail_cfg.get("blocks_per_stage", 2),
            )
            self.dual_stream_fusion = DualStreamFusion(
                hidden_dim=hidden_dim,
                num_heads=config["model"]["fusion"]["num_heads"],
                dropout=config["model"]["dropout"],
            )

        fusion_type = config["model"]["fusion"]["type"]
        if fusion_type == "cross_attention":
            self.fusion = CrossAttentionFusion(
                hidden_dim=hidden_dim,
                num_heads=config["model"]["fusion"]["num_heads"],
                dropout=config["model"]["dropout"],
            )
        elif fusion_type == "concat_mlp":
            self.fusion = ConcatMLPFusion(
                image_dim=hidden_dim,
                text_dim=hidden_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                dropout=config["model"]["dropout"],
            )
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}")

        self.distribution_head = EmotionDistributionHead(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_emotions=len(EMOTION_NAMES),
            dropout=config["model"]["dropout"],
        )

        self.region_head = None
        self.reasoner = None
        reasoning_cfg = config["model"].get("reasoning", {})
        self.use_reasoning = self.variant == "full" and reasoning_cfg.get("enabled", False)
        if self.use_reasoning:
            self.reasoner = CoarseToFineReasoner(
                hidden_dim=hidden_dim,
                num_heads=config["model"]["fusion"]["num_heads"],
                num_emotions=len(EMOTION_NAMES),
                selector_ratios=reasoning_cfg.get("selector_ratios", [0.1, 0.2, 0.3]),
                region_method=config["model"]["region_head"]["method"],
                dropout=config["model"]["dropout"],
                explicit_reasoning_cfg=reasoning_cfg.get("explicit_tokens", {}),
            )
        elif self.variant == "full":
            self.region_head = QueryConditionedRegionHead(
                hidden_dim=hidden_dim,
                num_heads=config["model"]["fusion"]["num_heads"],
                method=config["model"]["region_head"]["method"],
            )

    @property
    def processor(self):
        return self.backbone.processor

    def _model_dtype(self) -> torch.dtype:
        for parameter in self.parameters():
            if parameter.is_floating_point():
                return parameter.dtype
        return torch.float32

    def _cast_tensor(self, tensor: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        if tensor is None:
            return None
        return tensor if tensor.dtype == dtype else tensor.to(dtype=dtype)

    def _module_dtype(self, module: nn.Module, fallback: torch.dtype = torch.float32) -> torch.dtype:
        for parameter in module.parameters():
            if parameter.is_floating_point():
                return parameter.dtype
        return fallback

    def _build_default_query_inputs(self, device: torch.device) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.default_emotion_queries:
            raise ValueError("No default emotion queries found in config.prompts.emotion_queries.")
        query_inputs = self.processor(
            text=self.default_emotion_queries,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
        )
        query_input_ids = query_inputs["input_ids"].to(device)
        query_attention_mask = (
            None
            if query_inputs.get("attention_mask") is None
            else query_inputs["attention_mask"].to(device)
        )
        return query_input_ids, query_attention_mask

    def _normalize_query_inputs(
        self,
        query_input_ids: Optional[torch.Tensor],
        query_attention_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if query_input_ids is None:
            return self._build_default_query_inputs(device)
        if query_input_ids.dim() != 2 or query_input_ids.size(0) != len(self.default_emotion_queries):
            # DataParallel scatters tensor kwargs by dim=0 and breaks shared query tensors.
            return self._build_default_query_inputs(device)
        return query_input_ids, query_attention_mask

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        backbone_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        query_input_ids: Optional[torch.Tensor] = None,
        query_attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        backbone_outputs = self.backbone.encode(
            pixel_values=pixel_values,
            input_ids=None if self.variant == "image_only" else input_ids,
            attention_mask=None if self.variant == "image_only" else attention_mask,
            backbone_kwargs=backbone_kwargs,
        )
        target_dtype = self._model_dtype()
        image_proj_dtype = self._module_dtype(self.image_proj, fallback=target_dtype)
        text_proj_dtype = self._module_dtype(self.text_proj, fallback=target_dtype)

        image_tokens = self.image_proj(self._cast_tensor(backbone_outputs.image_tokens, image_proj_dtype))
        image_global = self.image_proj(self._cast_tensor(backbone_outputs.image_global, image_proj_dtype))
        text_tokens = self.text_proj(self._cast_tensor(backbone_outputs.text_tokens, text_proj_dtype))
        text_global = self.text_proj(self._cast_tensor(backbone_outputs.text_global, text_proj_dtype))
        detail_tokens = None
        detail_global = None
        can_use_detail_stream = (
            self.detail_stream is not None
            and pixel_values.dim() == 4
            and pixel_values.size(1) in {1, 3}
        )
        if can_use_detail_stream:
            detail_outputs = self.detail_stream(self._cast_tensor(pixel_values, target_dtype))
            detail_tokens = self._cast_tensor(detail_outputs.tokens, target_dtype)
            detail_global = self._cast_tensor(detail_outputs.global_repr, target_dtype)
        elif self.detail_stream is not None and not self._warned_detail_stream_input:
            self._warned_detail_stream_input = True
            warnings.warn(
                "detail_stream is enabled but pixel_values are not image-like [B,C,H,W]. "
                "This is common for Auto VLM processors (e.g., Qwen2.5-VL). "
                "Detail stream is skipped for this run.",
                stacklevel=2,
            )

        if self.variant == "image_only":
            fused = {"global_repr": image_global, "image_tokens": image_tokens, "text_tokens": text_tokens, "image_global": image_global}
        else:
            if self.dual_stream_fusion is not None and detail_tokens is not None and detail_global is not None:
                dual_stream = self.dual_stream_fusion(
                    semantic_tokens=image_tokens,
                    detail_tokens=detail_tokens,
                    semantic_global=image_global,
                    detail_global=detail_global,
                    text_global=text_global,
                )
                image_tokens = dual_stream["image_tokens"]
                image_global = dual_stream["image_global"]
            fused = self.fusion(image_tokens, text_tokens, image_global, text_global)

        emotion_logits = self.distribution_head(fused["global_repr"])
        outputs: Dict[str, torch.Tensor] = {
            "emotion_logits": emotion_logits,
            "emotion_distribution": torch.softmax(emotion_logits, dim=-1),
            "fused_repr": fused["global_repr"],
            "image_tokens": fused["image_tokens"],
            "image_global": fused.get("image_global", image_global),
            "detail_tokens": detail_tokens,
            "region_logits": None,
            "region_maps": None,
        }

        if self.region_head is not None or self.reasoner is not None:
            query_input_ids, query_attention_mask = self._normalize_query_inputs(
                query_input_ids=query_input_ids,
                query_attention_mask=query_attention_mask,
                device=image_tokens.device,
            )
            query_states = self.backbone.encode_text(query_input_ids, query_attention_mask)
            query_global = self.text_proj(self._cast_tensor(query_states["text_global"], text_proj_dtype))
            batch_size = fused["image_tokens"].size(0)
            query_global = query_global.unsqueeze(0).expand(batch_size, -1, -1)
            if self.reasoner is not None:
                reasoned = self.reasoner(
                    image_tokens=fused["image_tokens"],
                    global_repr=fused["global_repr"],
                    query_embeddings=query_global,
                    training=self.training,
                )
                outputs.update(reasoned)
                outputs["emotion_distribution"] = torch.softmax(outputs["emotion_logits"], dim=-1)
                outputs["patch_grid"] = torch.tensor(reasoned["patch_grid"], device=pixel_values.device)
            else:
                region_logits, patch_grid = self.region_head(fused["image_tokens"], query_global)
                outputs.update(
                    {
                        "region_logits": region_logits,
                        "region_maps": torch.sigmoid(region_logits),
                        "patch_grid": torch.tensor(patch_grid, device=pixel_values.device),
                    }
                )
        return outputs


def freeze_backbone(model: EmotionVLM, freeze: bool, trainable_keywords: Optional[list[str]] = None) -> None:
    # Keep existing requires_grad flags when freeze=False.
    # This is important for PEFT/LoRA where trainable flags are already set by get_peft_model.
    if not freeze:
        return
    for name, parameter in model.backbone.named_parameters():
        parameter.requires_grad = False
        if trainable_keywords and any(keyword in name for keyword in trainable_keywords):
            parameter.requires_grad = True


def maybe_enable_lora(model: EmotionVLM, lora_config: Dict) -> EmotionVLM:
    if not lora_config.get("enabled"):
        return model
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError("peft is required for LoRA support.") from exc

    config = LoraConfig(
        r=lora_config["r"],
        lora_alpha=lora_config["alpha"],
        lora_dropout=lora_config["dropout"],
        bias="none",
        target_modules=lora_config.get("target_modules", ["q_proj", "v_proj"]),
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    model.backbone.model = get_peft_model(model.backbone.model, config)
    return model
