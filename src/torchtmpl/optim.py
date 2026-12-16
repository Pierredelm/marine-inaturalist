"""Perte, optimiseur et planificateur (équivalent de optim.py du template, extrait du trainer)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def get_loss(label_smoothing: float = 0.0) -> nn.Module:
    """Entropie croisée (le logit adjustment est appliqué sur les logits avant cette perte)."""
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def compute_logit_adjustment(class_counts: Any, tau: float) -> torch.Tensor | None:
    """Vecteur tau * log(pi_c) à ajouter aux logits pendant l'entraînement (Logit-Adjusted CE, Menon et al. 2021).

    Le modèle doit alors « mériter » davantage les classes fréquentes ; à l'inférence on utilise les logits bruts,
    ce qui revient à favoriser les espèces rares (utile pour le Macro-F1). Retourne None si tau == 0.
    """
    if tau == 0.0 or class_counts is None:
        return None
    counts = torch.as_tensor(class_counts, dtype=torch.float32)
    total = float(counts.sum().item())
    if total <= 0.0:
        return None
    priors = counts / total
    adj = torch.zeros_like(priors)
    present = counts > 0
    adj[present] = tau * torch.log(priors[present] + 1e-12)
    return adj.view(1, -1)


def get_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW avec weight decay sur les matrices de poids uniquement (pas sur les biais ni les normalisations 1D)."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 else decay).append(p)
    param_groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    steps_per_epoch: int,
    warmup_epochs: float,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Montée linéaire (warmup) puis décroissance en cosinus jusqu'à lr * min_lr_ratio, mise à jour à chaque batch."""
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(warmup_epochs * steps_per_epoch)
    floor = min_lr_ratio

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
