"""Classe de base commune à tous les classifieurs du projet (contrat forward / init_weights)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class BaseVisionClassifier(nn.Module, ABC):
    """Classe de base abstraite imposant le contrat de tous les classifieurs du projet."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Calcule les logits bruts de forme (B, num_classes) depuis un lot (B, C, H, W)."""

    @abstractmethod
    def init_weights(self) -> None:
        """Initialise les poids du réseau depuis zéro (sans pré-entraînement externe)."""

    @property
    def num_trainable_params(self) -> int:
        """Retourne le nombre total de paramètres entraînables du modèle."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
