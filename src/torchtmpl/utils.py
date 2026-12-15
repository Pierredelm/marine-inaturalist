"""Outils transverses repris du template : dossier unique par run, fiche résumé, graines, préchargement GPU."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from typing import Any, Iterator

import numpy as np
import torch
import yaml


def generate_unique_logpath(logdir: str | Path, raw_run_name: str) -> Path:
    """Retourne un chemin inexistant de la forme logdir/raw_run_name_<i> (comme dans le template)."""
    i = 0
    while True:
        log_path = Path(logdir) / f"{raw_run_name}_{i}"
        if not log_path.exists():
            return log_path
        i += 1


def get_git_info(repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Identifiant du commit courant et présence de modifications non commitées (certificat de version du code)."""
    cwd = str(repo_dir) if repo_dir is not None else None

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit or "inconnu (pas de dépôt git)",
        "dirty": bool(status) if status is not None else None,
    }


def seed_everything(seed: int) -> None:
    """Initialise l'ensemble des générateurs aléatoires et active les optimisations CUDA/TF32."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")  # Active les Tensor Cores TF32 sur GPU NVIDIA RTX


def save_run_config(run_dir: Path, cfg: dict[str, Any]) -> Path:
    """Copie la configuration effective (après surcharges CLI) dans le dossier du run."""
    path = run_dir / "config.yaml"
    with open(path, mode="w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return path


def _model_summary(model: torch.nn.Module, image_size: int) -> str:
    """Résumé de l'architecture via torchinfo (repli sur repr(model) si torchinfo est absent)."""
    try:
        import torchinfo

        device = next(model.parameters()).device
        stats = torchinfo.summary(
            model,
            input_size=(1, 3, image_size, image_size),
            device=device,
            depth=3,
            verbose=0,
        )
        return str(stats)
    except Exception:  # torchinfo absent ou modèle non traçable : le résumé reste informatif
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return f"{model}\n\nParamètres entraînables : {n_params:,}"


def write_run_summary(
    run_dir: Path,
    cfg: dict[str, Any],
    model: torch.nn.Module,
    train_size: int,
    val_size: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Écrit summary.txt : commande, commit, machine, config, architecture et datasets (fiche d'expérience)."""
    # Le job SLURM tourne depuis la copie git du code ($TMPDIR/code) : le dossier courant est le bon dépôt.
    # Repli sur le dossier du paquet pour une installation éditable lancée depuis ailleurs.
    git = get_git_info()
    if git["dirty"] is None:
        git = get_git_info(Path(__file__).resolve().parent)
    image_size = int(cfg.get("data", {}).get("image_size", 224))
    lines = [
        f"Dossier du run : {run_dir}",
        f"Date           : {datetime.now().isoformat(timespec='seconds')}",
        f"Machine        : {platform.node()}",
        f"Job SLURM      : {os.environ.get('SLURM_JOB_ID', '-')}",
        f"Commit         : {git['commit']}" + (" (avec modifications non commitées !)" if git["dirty"] else ""),
        "",
        "## Commande",
        " ".join(sys.argv),
        "",
    ]
    if extra:
        lines += ["## Informations complémentaires"] + [f"{k} : {v}" for k, v in extra.items()] + [""]
    lines += [
        "## Configuration",
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        "## Datasets",
        f"Train      : {train_size:,} images",
        f"Validation : {val_size:,} images",
        "",
        "## Architecture",
        _model_summary(model, image_size),
        "",
    ]
    path = run_dir / "summary.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class CudaPrefetcher:
    """Précharge le batch suivant en VRAM sur un flux CUDA secondaire pendant le calcul GPU."""

    def __init__(
        self,
        loader: Any,
        device: torch.device,
        channels_last: bool = True,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.loader = loader
        self.device = device
        self.channels_last = channels_last and device.type == "cuda"
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        if device.type == "cuda":
            self.mean = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
            self.inv_std = 1.0 / (torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0)
        else:
            self.mean = None
            self.inv_std = None

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        # Délègue .dataset, .sampler (DDP set_epoch), .batch_size, etc. au DataLoader sous-jacent
        return getattr(self.loader, name)

    def _to_gpu(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Transfère un lot CPU vers la mémoire GPU de manière non bloquante."""
        images, labels = batch
        images = images.to(self.device, non_blocking=True)
        if images.dtype == torch.uint8:
            images = (images.to(dtype=torch.float32) - self.mean) * self.inv_std
        if self.channels_last:
            images = images.to(memory_format=torch.channels_last)
        labels = labels.to(self.device, non_blocking=True)
        return images, labels

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if self.stream is None:
            yield from self.loader
            return

        loader_iter = iter(self.loader)
        try:
            next_batch = next(loader_iter)
        except StopIteration:
            return

        with torch.cuda.stream(self.stream):
            next_images, next_labels = self._to_gpu(next_batch)

        while True:
            current_stream = torch.cuda.current_stream(self.device)
            current_stream.wait_stream(self.stream)
            images, labels = next_images, next_labels
            images.record_stream(current_stream)
            labels.record_stream(current_stream)

            try:
                raw_next = next(loader_iter)
            except StopIteration:
                yield images, labels
                break

            with torch.cuda.stream(self.stream):
                next_images, next_labels = self._to_gpu(raw_next)

            yield images, labels
