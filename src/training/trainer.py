"""Moteur d'entraînement PyTorch (AMP bfloat16/fp16 #important ça m'a fait planter des runs, channels_last, scheduler cosinus, DDP et checkpoints)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, is_dataclass, replace
import gc
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.models import BaseVisionClassifier
from src.training.metrics import ClassificationMetricTracker, EpochMetrics
from src.utils.checkpoint import CheckpointManager
from src.utils.device import DeviceContext, wrap_model_for_device
from src.utils.logger import ExperimentLogger


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparamètres de la boucle d'entraînement et des chemins de sortie."""

    epochs: int = 20
    val_every: int = 1
    lr: float = 1e-3
    warmup_epochs: float = 1.0
    min_lr_ratio: float = 0.01
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    logit_adjust_tau: float = 0.75
    max_grad_norm: float = 1.0
    use_amp: bool = True
    channels_last: bool = True
    checkpoints_dir: Path = Path("checkpoints")
    logs_dir: Path = Path("logs")

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> TrainConfig:
        """Instancie TrainConfig depuis le dictionnaire de configuration YAML."""
        train_cfg = cfg.get("train", {})
        paths_cfg = cfg.get("paths", {})
        return cls(
            epochs=int(train_cfg.get("epochs", 20)),
            val_every=int(train_cfg.get("val_every", 1)),
            lr=float(train_cfg.get("lr", 1e-3)),
            warmup_epochs=float(train_cfg.get("warmup_epochs", 1.0)),
            min_lr_ratio=float(train_cfg.get("min_lr_ratio", 0.01)),
            weight_decay=float(train_cfg.get("weight_decay", 0.05)),
            label_smoothing=float(train_cfg.get("label_smoothing", 0.1)),
            logit_adjust_tau=float(train_cfg.get("logit_adjust_tau", 0.75)),
            max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
            use_amp=bool(train_cfg.get("use_amp", True)),
            channels_last=bool(train_cfg.get("channels_last", True)),
            checkpoints_dir=Path(paths_cfg.get("checkpoints_dir", "checkpoints")),
            logs_dir=Path(paths_cfg.get("logs_dir", "logs")),
        )


class BaseTrainer(ABC):
    """Classe de base abstraite préparant le modèle et le format mémoire sur le périphérique cible."""

    def __init__(
        self,
        model: BaseVisionClassifier,
        config: TrainConfig,
        device_ctx: DeviceContext,
    ) -> None:
        self.num_classes = model.config.num_classes
        self.config = config
        self.ctx = device_ctx
        self.model = wrap_model_for_device(model, device_ctx, channels_last=config.channels_last)
        self.memory_format = (
            torch.channels_last
            if (config.channels_last and device_ctx.device.type == "cuda")
            else torch.contiguous_format
        )

    @abstractmethod
    def train_epoch(self, loader: DataLoader, epoch: int) -> EpochMetrics:
        """Exécute une passe complète d'entraînement sur le DataLoader d'apprentissage."""

    @abstractmethod
    def validate(self, loader: DataLoader) -> EpochMetrics:
        """Évalue le modèle sur le DataLoader de validation sans calcul de gradient."""

    @abstractmethod
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume_path: Path | None = None,
        init_from_path: Path | None = None,
    ) -> None:
        """Pilote l'entraînement multi-epochs avec sauvegarde atomique et reprise optionnelle."""


class MarineTrainer(BaseTrainer):
    """Entraîneur complet gérant AdamW, warmup + cosinus, AMP, écrêtage de gradients et logs."""

    def __init__(
        self,
        model: BaseVisionClassifier,
        config: TrainConfig,
        device_ctx: DeviceContext,
        class_counts: Any | None = None,
    ) -> None:
        super().__init__(model, config, device_ctx)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
        self.optimizer = torch.optim.AdamW(self._build_param_groups(), lr=config.lr)
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self.logit_adjustment: torch.Tensor | None = None
        if class_counts is not None:
            self._set_logit_adjustment(class_counts)

        self.use_bf16 = bool(
            config.use_amp
            and device_ctx.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=False)
            if self.use_bf16
            else self.ctx.create_scaler()
        )

        self.tracker = ClassificationMetricTracker(num_classes=self.num_classes)
        model_prefix = getattr(model.config, "name", "cnn_rnn")
        self.ckpt_manager = CheckpointManager(config.checkpoints_dir, prefix=model_prefix)
        self.logger = ExperimentLogger(config.logs_dir, enabled=self.ctx.is_main_process)
        self.skipped_steps = 0

    def _extract_class_counts(self, dataset: Any) -> torch.Tensor | None:
        """Extrait les effectifs par classe depuis le dataset d'entraînement (sans itérer sur les images)."""
        indices: Any = None
        ds = dataset
        while isinstance(ds, Subset):
            if indices is None:
                indices = np.asarray(ds.indices, dtype=np.int64)
            else:
                indices = np.asarray(ds.indices, dtype=np.int64)[indices]
            ds = ds.dataset

        raw_labels: np.ndarray | None = None
        if hasattr(ds, "labels") and ds.labels is not None:
            raw_labels = np.asarray(ds.labels, dtype=np.int64)
        elif hasattr(ds, "targets") and ds.targets is not None:
            raw_labels = np.asarray(ds.targets, dtype=np.int64)
        elif hasattr(ds, "samples") and ds.samples is not None:
            raw_labels = np.asarray([int(item[1]) for item in ds.samples], dtype=np.int64)

        if raw_labels is None:
            return None
        if indices is not None:
            raw_labels = raw_labels[indices]
        counts = np.bincount(raw_labels, minlength=self.num_classes)
        return torch.from_numpy(counts)

    def _set_logit_adjustment(self, class_counts: Any) -> None:
        """Prépare le vecteur tau * log(pi_c + eps) pour l'ajustement des logits en entraînement."""
        if self.config.logit_adjust_tau == 0.0:
            self.logit_adjustment = None
            return
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        total = float(counts.sum().item())
        if total <= 0.0:
            self.logit_adjustment = None
            return
        priors = counts / total
        adj = torch.zeros_like(priors)
        present = counts > 0
        adj[present] = self.config.logit_adjust_tau * torch.log(priors[present] + 1e-12)
        self.logit_adjustment = adj.to(device=self.ctx.device, dtype=torch.float32).view(1, -1)

    @staticmethod
    def _release_loader_workers(loader: Any) -> None:
        """Arrête explicitement les workers persistants d'un DataLoader pour libérer la RAM CPU."""
        raw_loader = getattr(loader, "loader", loader)
        iterator = getattr(raw_loader, "_iterator", None)
        if iterator is not None and hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
            raw_loader._iterator = None
        gc.collect()

    def _autocast_ctx(self):
        """Retourne le contexte AMP en bfloat16 (si supporté) ou float16."""
        if self.config.use_amp and self.ctx.device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=True)
        return self.ctx.autocast()

    def _build_param_groups(self) -> list[dict[str, Any]]:
        """Sépare les paramètres 2D+ (avec weight_decay) des biais et normalisations 1D (sans weight_decay)."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for p in self.model.parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim < 2 else decay).append(p)
        return [
            {"params": decay, "weight_decay": self.config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def _build_scheduler(self, steps_per_epoch: int) -> torch.optim.lr_scheduler.LRScheduler:
        """Construit un planificateur à montée linéaire (warmup) suivie d'une décroissance en cosinus."""
        total_steps = max(1, self.config.epochs * steps_per_epoch)
        warmup_steps = int(self.config.warmup_epochs * steps_per_epoch)
        floor = self.config.min_lr_ratio

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _to_device_batch(self, images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Transfère un lot d'images et d'étiquettes vers le périphérique cible si nécessaire."""
        if images.device != self.ctx.device:
            images = images.to(self.ctx.device, non_blocking=True)
        if images.dtype == torch.uint8:
            if not hasattr(self, "_norm_mean") or self._norm_mean.device != self.ctx.device:
                self._norm_mean = (
                    torch.tensor((0.485, 0.456, 0.406), device=self.ctx.device, dtype=torch.float32).view(1, 3, 1, 1)
                    * 255.0
                )
                self._norm_inv_std = 1.0 / (
                    torch.tensor((0.229, 0.224, 0.225), device=self.ctx.device, dtype=torch.float32).view(1, 3, 1, 1)
                    * 255.0
                )
            images = (images.to(dtype=torch.float32) - self._norm_mean) * self._norm_inv_std
        if self.memory_format == torch.channels_last and not images.is_contiguous(memory_format=torch.channels_last):
            images = images.to(memory_format=torch.channels_last)
        if labels.device != self.ctx.device:
            labels = labels.to(self.ctx.device, non_blocking=True)
        return images, labels

    def _step_batch(self, images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
        """Exécute passe avant, rétro-propagation, écrêtage des gradients et mise à jour AdamW."""
        self.optimizer.zero_grad(set_to_none=True)

        with self._autocast_ctx():
            logits = self.model(images)

        # Calcul de la perte en FP32 pour éviter tout Inf/NaN en BF16/FP16 sur log_softmax
        loss_logits = logits.float()
        if self.logit_adjustment is not None:
            loss_logits = loss_logits + self.logit_adjustment
        loss = self.criterion(loss_logits, labels)

        if self.scaler.is_enabled():
            prev_step_count = getattr(self.optimizer, "_step_count", 0)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            step_executed = getattr(self.optimizer, "_step_count", 0) > prev_step_count
            gn_val = float(grad_norm.item())
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            gn_val = float(grad_norm.item())
            step_executed = math.isfinite(gn_val) and bool(torch.isfinite(loss).item())
            if step_executed:
                self.optimizer.step()
            else:
                self.optimizer.zero_grad(set_to_none=True)

        if not step_executed:
            self.skipped_steps += 1

        return logits.detach(), loss.detach(), gn_val, step_executed

    def train_epoch(self, loader: DataLoader, epoch: int) -> EpochMetrics:
        """Exécute une epoch complète d'entraînement et retourne les métriques agrégées."""
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(epoch)

        self.model.train()
        self.tracker.reset()
        self.skipped_steps = 0

        running_loss = torch.zeros((), device=self.ctx.device, dtype=torch.float32)
        valid_batches = 0

        iterator = (
            tqdm(loader, desc=f"Epoch {epoch:02d}/{self.config.epochs:02d} [Entraînement]", leave=False, mininterval=2.0)
            if self.ctx.is_main_process
            else loader
        )
        for step_idx, (images, labels) in enumerate(iterator):
            images, labels = self._to_device_batch(images, labels)
            logits, loss_tensor, gn_val, step_executed = self._step_batch(images, labels)
            if self.scheduler is not None and step_executed:
                self.scheduler.step()

            if step_executed:
                running_loss += loss_tensor.float()
                valid_batches += 1
                self.tracker.update(logits, labels, 0.0)

            if self.ctx.is_main_process and (step_idx == 0 or (step_idx + 1) % 5 == 0 or not step_executed):
                iterator.set_postfix(
                    loss=f"{float(loss_tensor.item()):.4f}",
                    gn=f"{gn_val:.2f}" if math.isfinite(gn_val) else "NaN!",
                    lr=f"{self.optimizer.param_groups[0]['lr']:.2e}",
                    refresh=False,
                )

        if self.skipped_steps and self.ctx.is_main_process:
            print(f"  [avertissement] {self.skipped_steps} lots à gradient non fini ignorés à l'epoch {epoch}")

        metrics = self.tracker.compute()
        if valid_batches > 0:
            avg_loss = float((running_loss / valid_batches).item())
            if is_dataclass(metrics):
                metrics = replace(metrics, loss=avg_loss)
            else:
                metrics.loss = avg_loss
        return metrics

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> EpochMetrics:
        """Évalue le modèle sur l'ensemble de validation (avec synchronisation DDP si distribué)."""
        self.model.eval()
        self.tracker.reset()

        val_loss = torch.zeros((), device=self.ctx.device, dtype=torch.float32)
        val_batches = 0

        iterator = (
            tqdm(loader, desc="Validation", leave=False, mininterval=2.0)
            if self.ctx.is_main_process
            else loader
        )
        for images, labels in iterator:
            images, labels = self._to_device_batch(images, labels)
            with self._autocast_ctx():
                logits = self.model(images)
            loss = self.criterion(logits.float(), labels)
            val_loss += loss.detach().float()
            val_batches += 1
            self.tracker.update(logits, labels, 0.0)

        self.tracker.sync_distributed(self.ctx.device)
        metrics = self.tracker.compute()
        if val_batches > 0:
            avg_loss = float((val_loss / val_batches).item())
            if is_dataclass(metrics):
                metrics = replace(metrics, loss=avg_loss)
            else:
                metrics.loss = avg_loss
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume_path: Path | None = None,
        init_from_path: Path | None = None,
    ) -> None:
        """Exécute la boucle d'entraînement sur toutes les epochs avec sauvegarde atomique."""
        start_epoch = 1
        best_f1 = -1.0

        if self.logit_adjustment is None and self.config.logit_adjust_tau != 0.0:
            counts = self._extract_class_counts(train_loader.dataset)
            if counts is not None:
                self._set_logit_adjustment(counts)
                if self.ctx.is_main_process and self.logit_adjustment is not None:
                    print(f"Logit-Adjusted CE activé (tau={self.config.logit_adjust_tau})")

        # Le planificateur doit exister avant toute reprise afin de restaurer son compteur de pas
        self.scheduler = self._build_scheduler(steps_per_epoch=len(train_loader))

        if resume_path is not None:
            resume_state = self.ckpt_manager.load(
                checkpoint_path=resume_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                device=self.ctx.device,
            )
            start_epoch = resume_state.start_epoch
            best_f1 = resume_state.best_metric
            if self.ctx.is_main_process:
                print(
                    f"Reprise depuis {resume_path} -> démarrage à l'epoch {start_epoch} "
                    f"(meilleur Macro-F1={best_f1:.4f})"
                )
        elif init_from_path is not None:
            init_state = self.ckpt_manager.load(
                checkpoint_path=init_from_path,
                model=self.model,
                device=self.ctx.device,
            )
            if self.ctx.is_main_process:
                print(
                    f"Poids initialisés depuis {init_from_path} (epoch source={init_state.start_epoch - 1}) "
                    f"-> démarrage propre à l'epoch 1 (best.pt sera mis à jour)"
                )

        try:
            for epoch in range(start_epoch, self.config.epochs + 1):
                t0 = time.perf_counter()
                train_m = self.train_epoch(train_loader, epoch)

                # Sauvegarde immédiate de *_last.pt avant la validation pour sécuriser l'epoch entraînée
                if self.ctx.is_main_process:
                    self.ckpt_manager.save(
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        scaler=self.scaler,
                        epoch=epoch,
                        best_metric=best_f1,
                        val_metrics=None,
                        is_best=False,
                    )

                should_validate = (epoch % max(1, self.config.val_every) == 0) or (epoch == self.config.epochs)
                if should_validate:
                    # Libère les workers d'entraînement avant d'allouer ceux de validation (limite 30 Go RAM)
                    self._release_loader_workers(train_loader)
                    val_m = self.validate(val_loader)
                    self._release_loader_workers(val_loader)
                    current_lr = self.optimizer.param_groups[0]["lr"]
                    elapsed = time.perf_counter() - t0

                    if self.ctx.is_main_process:
                        is_best = val_m.macro_f1 > best_f1
                        if is_best:
                            best_f1 = val_m.macro_f1

                        self.ckpt_manager.save(
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            scaler=self.scaler,
                            epoch=epoch,
                            best_metric=best_f1,
                            val_metrics=val_m,
                            is_best=is_best,
                        )
                        self.logger.log_epoch(epoch, current_lr, elapsed, train_m, val_m)

                        print(
                            f"Epoch {epoch:02d}/{self.config.epochs:02d} ({elapsed:.1f}s) | "
                            f"Perte Train : {train_m.loss:.4f} Acc : {train_m.top1_acc:.2%} | "
                            f"Perte Val : {val_m.loss:.4f} Acc : {val_m.top1_acc:.2%} Macro-F1 : {val_m.macro_f1:.4f}"
                        )
                        if is_best:
                            print(
                                f"  -> Nouveau meilleur checkpoint enregistré ({self.ckpt_manager.best_path}) | "
                                f"Macro-F1={best_f1:.4f}"
                            )
                else:
                    current_lr = self.optimizer.param_groups[0]["lr"]
                    elapsed = time.perf_counter() - t0
                    if self.ctx.is_main_process:
                        empty_val = EpochMetrics(loss=float("nan"), top1_acc=0.0, macro_f1=0.0)
                        self.logger.log_epoch(epoch, current_lr, elapsed, train_m, empty_val)
                        print(
                            f"Epoch {epoch:02d}/{self.config.epochs:02d} ({elapsed:.1f}s) | "
                            f"Perte Train : {train_m.loss:.4f} Acc : {train_m.top1_acc:.2%} | "
                            f"Validation différée (val_every={self.config.val_every})"
                        )

                self.ctx.barrier()
        except Exception as exc:
            self.logger.log_exception(exc)
            raise