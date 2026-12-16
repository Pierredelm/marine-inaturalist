"""Vérification rapide des architectures (comme dans le template) : `python -m torchtmpl.models`.

Pour chaque modèle enregistré : forme de sortie, absence de NaN et gradients non nuls sur un petit batch.
"""

from __future__ import annotations

import torch

from torchtmpl.models import build_model, list_registered_models

NUM_CLASSES = 10
BATCH_SIZE = 4
IMAGE_SIZE = 224


def check_model(name: str) -> None:
    model = build_model({"data": {"num_classes": NUM_CLASSES}, "model": {"name": name, "pretrained": False}})
    inputs = torch.randn(BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE)
    logits = model(inputs)
    logits.sum().backward()

    assert logits.shape == (BATCH_SIZE, NUM_CLASSES), f"{name} : sortie {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), f"{name} : valeurs non finies dans les logits"
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads), f"{name} : paramètre sans gradient"
    print(f"{name:<24} OK | {model.num_trainable_params:>12,} paramètres | sortie {tuple(logits.shape)}")


if __name__ == "__main__":
    for model_name in list_registered_models():
        check_model(model_name)
