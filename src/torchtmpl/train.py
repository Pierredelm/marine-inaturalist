"""Point d'entrée principal pour l'entraînement (Windows, macOS MPS et cluster Linux DDP)."""

from __future__ import annotations

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # Évite le contrôle réseau PyPI au spawn des workers
os.environ.setdefault("MPLBACKEND", "Agg")  # Garantit un backend sans affichage graphique (SSH / SLURM)
os.environ.setdefault("OMP_NUM_THREADS", "1")  # Évite la sur-souscription CPU entre workers DataLoader
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import argparse
from dataclasses import replace
from pathlib import Path
import torch

from torchtmpl.data import LoaderConfig, create_dataloaders
from torchtmpl.transforms import MarineTransformBuilder, TransformConfig
from torchtmpl.models import build_model, get_model_name
from torchtmpl.trainer import MarineTrainer, TrainConfig
from torchtmpl.config import load_config
from torchtmpl.device import cleanup_device, setup_device
from torchtmpl.utils import (
    CudaPrefetcher,
    generate_unique_logpath,
    save_run_config,
    seed_everything,
    write_run_summary,
)


class ExperimentRunner:
    """Orchestre le chargement de la configuration, des données, du modèle et de l'entraînement."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.raw_cfg = load_config(args.config, data_root_override=args.data_root)
        self.seed = int(self.raw_cfg["data"]["seed"])
        self.cluster_mode = bool(getattr(args, "cluster", False))
        self.max_samples = getattr(args, "max_samples", None) or self.raw_cfg.get("data", {}).get("max_samples")

        self.transform_cfg = TransformConfig.from_dict(self.raw_cfg)
        loader_cfg = LoaderConfig.from_dict(self.raw_cfg)
        if args.batch_size is not None:
            loader_cfg = replace(loader_cfg, batch_size=args.batch_size)
        if args.num_workers is not None:
            loader_cfg = replace(loader_cfg, num_workers=args.num_workers)
        self.loader_cfg = loader_cfg

        train_cfg = TrainConfig.from_dict(self.raw_cfg)
        if args.epochs is not None:
            train_cfg = replace(train_cfg, epochs=args.epochs)
        if self.max_samples is not None and int(self.max_samples) > 0:
            train_cfg = replace(train_cfg, val_every=1)
        self.train_cfg = train_cfg
        self.use_cuda_prefetcher = bool(self.raw_cfg.get("train", {}).get("use_cuda_prefetcher", False))

    def _prepare_run_dir(self, ctx) -> Path:
        """Crée logs/<modèle>_<i>/ (un dossier unique par run, comme le template) et y redirige les sorties.

        En DDP, le rang 0 choisit le dossier et le diffuse aux autres rangs.
        """
        base = Path(self.raw_cfg.get("paths", {}).get("logs_dir", "logs"))
        forced = getattr(self.args, "run_dir", None)
        if forced is not None:
            run_dir = forced.resolve()
            last = run_dir / f"{get_model_name(self.raw_cfg)}_last.pt"
            if self.args.resume is None and last.exists():
                self.args.resume = last  # job précédent coupé par la limite de temps : on reprend
        elif ctx.is_main_process:
            run_dir = generate_unique_logpath(base, get_model_name(self.raw_cfg))
        else:
            run_dir = None
        if ctx.is_distributed:
            box = [str(run_dir) if run_dir else None]
            torch.distributed.broadcast_object_list(box, src=0)
            run_dir = Path(box[0])
        if ctx.is_main_process:
            run_dir.mkdir(parents=True, exist_ok=True)
        if ctx.is_distributed:
            torch.distributed.barrier()
        self.train_cfg = replace(self.train_cfg, logs_dir=run_dir, checkpoints_dir=run_dir)
        return run_dir

    def run(self) -> None:
        """Initialise le contexte matériel et exécute l'apprentissage complet."""
        ctx = setup_device(use_amp=self.train_cfg.use_amp)
        try:
            seed_everything(self.seed + ctx.rank)
            run_dir = self._prepare_run_dir(ctx)

            t_builder = MarineTransformBuilder(self.transform_cfg)
            paths_cfg = self.raw_cfg.get("paths", {})
            data_cfg = self.raw_cfg.get("data", {})

            train_loader, val_loader, detected_num_classes = create_dataloaders(
                manifests_dir=paths_cfg.get("manifests_dir", "manifests"),
                train_transform=t_builder.build_train(),
                val_transform=t_builder.build_val(),
                loader_cfg=self.loader_cfg,
                is_distributed=ctx.is_distributed,
                cluster_mode=self.cluster_mode,
                images_dir=paths_cfg.get("images_dir", paths_cfg.get("data_root")),
                val_ratio=float(data_cfg.get("val_ratio", 0.2)),
                seed=self.seed,
                class_map_out_dir=run_dir if ctx.is_main_process else None,
                max_samples=int(self.max_samples) if self.max_samples is not None else None,
            )

            # En mode cluster, ajuste num_classes au nombre réel de dossiers d'espèces détectés
            if detected_num_classes is not None:
                self.raw_cfg.setdefault("data", {})["num_classes"] = detected_num_classes

            if ctx.device.type == "cuda" and self.use_cuda_prefetcher:
                train_loader = CudaPrefetcher(train_loader, ctx.device, self.train_cfg.channels_last)
                val_loader = CudaPrefetcher(val_loader, ctx.device, self.train_cfg.channels_last)

            model = build_model(self.raw_cfg)
            trainer = MarineTrainer(
                model=model,
                config=self.train_cfg,
                device_ctx=ctx,
            )

            if ctx.is_main_process:
                mode_label = "Cluster ImageFolder (sans shard)" if self.cluster_mode else "Local (manifestes / dataset.bin)"
                print(f"Mode données    : {mode_label}")
                print(f"Périphérique    : {ctx.device} (DDP={ctx.is_distributed}, world_size={ctx.world_size})")
                print(
                    f"Modèle          : {get_model_name(self.raw_cfg)} "
                    f"({model.num_trainable_params:,} paramètres entraînables | {model.config.num_classes} classes)"
                )
                print(f"Train / Val     : {len(train_loader.dataset):,} / {len(val_loader.dataset):,} images")
                print(
                    f"Epochs          : {self.train_cfg.epochs} | Batch size : {self.loader_cfg.batch_size} | "
                    f"Workers : {self.loader_cfg.num_workers} | Channels-Last : {self.train_cfg.channels_last}"
                )
                print("-" * 72)

            if ctx.is_main_process:
                save_run_config(run_dir, self.raw_cfg)
                write_run_summary(
                    run_dir, self.raw_cfg, model, len(train_loader.dataset), len(val_loader.dataset),
                    extra={"cluster": self.cluster_mode, "max_samples": self.max_samples},
                )
                print(f"Dossier du run  : {run_dir}")

            trainer.fit(
                train_loader,
                val_loader,
                resume_path=self.args.resume,
                init_from_path=getattr(self.args, "init_from", None),
            )
        finally:
            cleanup_device(ctx)
