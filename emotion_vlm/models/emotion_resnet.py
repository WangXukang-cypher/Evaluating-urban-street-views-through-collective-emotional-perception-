from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EmotionResNetOutput:
    tokens: torch.Tensor
    global_repr: torch.Tensor
    stage_features: List[torch.Tensor]


class MultiHeadConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, reduction: int = 16) -> None:
        super().__init__()
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.branch_dilated = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, max(in_channels // reduction, 8), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(in_channels // reduction, 8), 3, kernel_size=1),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.gate(x).flatten(2), dim=1).unsqueeze(-1)
        branches = torch.stack(
            [self.branch3(x), self.branch5(x), self.branch_dilated(x)],
            dim=1,
        )
        fused = (branches * weights.unsqueeze(2)).sum(dim=1)
        return self.act(self.proj(fused) + self.shortcut(x))


class VerticalAttentionPyramid(nn.Module):
    def __init__(self, stage_channels: List[int], hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.summary_projs = nn.ModuleList([nn.Linear(channels, hidden_dim) for channels in stage_channels])
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, channels),
                    nn.Sigmoid(),
                )
                for channels in stage_channels
            ]
        )

    def forward(self, stage_features: List[torch.Tensor]) -> List[torch.Tensor]:
        summaries = []
        for feature_map, projector in zip(stage_features, self.summary_projs):
            pooled = F.adaptive_avg_pool2d(feature_map, output_size=1).flatten(1)
            summaries.append(projector(pooled))
        tokens = torch.stack(summaries, dim=1)
        attended, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm(tokens + attended)

        enhanced = []
        for index, feature_map in enumerate(stage_features):
            gate = self.gates[index](tokens[:, index]).unsqueeze(-1).unsqueeze(-1)
            enhanced.append(feature_map + gate * feature_map)
        return enhanced


class EmotionResNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        stage_channels: List[int] | None = None,
        hidden_dim: int = 512,
        num_heads: int = 8,
        blocks_per_stage: int = 2,
    ) -> None:
        super().__init__()
        stage_channels = stage_channels or [64, 128, 256, 512]
        self.hidden_dim = hidden_dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stage_channels[0], kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(stage_channels[0]),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        stages: List[nn.Module] = []
        current_channels = stage_channels[0]
        for stage_index, stage_width in enumerate(stage_channels):
            blocks: List[nn.Module] = []
            for block_index in range(blocks_per_stage):
                stride = 2 if stage_index > 0 and block_index == 0 else 1
                blocks.append(MultiHeadConvBlock(current_channels, stage_width, stride=stride))
                current_channels = stage_width
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)
        self.vertical_attention = VerticalAttentionPyramid(stage_channels, hidden_dim, num_heads)
        self.laterals = nn.ModuleList([nn.Conv2d(channels, hidden_dim, kernel_size=1) for channels in stage_channels])
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, pixel_values: torch.Tensor) -> EmotionResNetOutput:
        x = self.stem(pixel_values)
        stage_features: List[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            stage_features.append(x)

        stage_features = self.vertical_attention(stage_features)
        fused_maps = []
        target_size = stage_features[0].shape[-2:]
        for feature_map, lateral in zip(stage_features, self.laterals):
            projected = lateral(feature_map)
            if projected.shape[-2:] != target_size:
                projected = F.interpolate(projected, size=target_size, mode="bilinear", align_corners=False)
            fused_maps.append(projected)

        fused_map = torch.stack(fused_maps, dim=0).mean(dim=0)
        tokens = fused_map.flatten(2).transpose(1, 2)
        tokens = self.output_norm(tokens)
        global_repr = fused_map.flatten(2).mean(dim=-1)
        return EmotionResNetOutput(tokens=tokens, global_repr=global_repr, stage_features=stage_features)

