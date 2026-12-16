"""Backbones pré-entraînés (timm), fine-tunés sur nos 2185 classes.

Le modèle « fait maison » reste convolutional_resnet (convnext.py) : celui-ci sert de point de
comparaison, même architecture ConvNeXt-Tiny mais initialisée sur ImageNet-22k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import timm
import torch

from torchtmpl.models import BaseVisionClassifier, register_model


@dataclass(frozen=True)
class PretrainedConfig:
    name: str = "pretrained"
    num_classes: int = 2185
    backbone: str = "convnextv2_tiny.fcmae_ft_in22k_in1k"
    pretrained: bool = True
    dropout: float = 0.1
    drop_path_rate: float = 0.1

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> PretrainedConfig:
        m = cfg.get("model", {})
        return cls(
            name="pretrained",
            num_classes=int(cfg.get("data", {}).get("num_classes", 2185)),
            backbone=str(m.get("backbone", cls.backbone)),
            pretrained=bool(m.get("pretrained", True)),
            dropout=float(m.get("dropout", 0.1)),
            drop_path_rate=float(m.get("drop_path_rate", 0.1)),
        )


@register_model("pretrained", PretrainedConfig)
class PretrainedClassifier(BaseVisionClassifier):
    def __init__(self, config: PretrainedConfig) -> None:
        super().__init__(config)
        # la tête de classification est recréée à la bonne taille, le reste garde les poids ImageNet
        self.net = timm.create_model(
            config.backbone,
            pretrained=config.pretrained,
            num_classes=config.num_classes,
            drop_rate=config.dropout,
            drop_path_rate=config.drop_path_rate,
        )

        # le pipeline normalise avec les stats ImageNet ; certains backbones (EfficientNetV2 "tf_") attendent
        # mean=std=0.5 : on convertit ici, sans rien changer au reste du code
        cfg = self.net.pretrained_cfg
        mean_in = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std_in = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        mean_m = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
        std_m = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)
        self.register_buffer("in_scale", std_in / std_m, persistent=False)
        self.register_buffer("in_shift", (mean_in - mean_m) / std_m, persistent=False)

    def init_weights(self) -> None:
        pass  # poids chargés par timm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * self.in_scale + self.in_shift)
