"""Évaluation hors ligne sur validation et génération de prédictions sur le jeu de test."""

from __future__ import annotations

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from torchtmpl.data import LoaderConfig, MarineSpeciesDataset, _worker_init_fn, create_dataloaders
from torchtmpl.transforms import MarineTransformBuilder, TransformConfig
from torchtmpl.models import build_model, get_model_name
from torchtmpl.config import load_config
from torchtmpl.device import cleanup_device, setup_device


class UnlabeledImageDataset(Dataset):
    """Dataset parcourant récursivement un dossier d'images de test non étiquetées."""

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}

    def __init__(self, image_dir: Path, transform: A.Compose, decode_min_side: int = 224) -> None:
        root = Path(image_dir)
        found: list[tuple[str, str]] = []
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                stem, ext = os.path.splitext(fname)
                if ext.lower() in self.IMAGE_EXTS:
                    found.append((os.path.join(dirpath, fname), stem))
        found.sort(key=lambda item: item[0])
        self.samples = found
        if not self.samples:
            raise FileNotFoundError(f"Aucune image trouvée dans le répertoire : {root.resolve()}")
        self.transform = transform
        self.decode_min_side = decode_min_side

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        path, stem = self.samples[idx]
        with open(path, "rb") as f:
            raw_bytes = f.read()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if self.decode_min_side > 0:
                img.draft("RGB", (self.decode_min_side, self.decode_min_side))
            if img.mode != "RGB":
                img = img.convert("RGB")
            arr = np.asarray(img, dtype=np.uint8)
        tensor = self.transform(image=arr)["image"]
        return tensor, stem


class ModelEvaluator:
    """Charge un checkpoint entraîné pour produire les métriques de validation ou les prédictions test."""

    def __init__(self, cfg: dict[str, Any], checkpoint_path: Path) -> None:
        self.cfg = cfg
        self.ctx = setup_device(use_amp=bool(cfg.get("train", {}).get("use_amp", True)))
        self.manifests_dir = Path(cfg["paths"]["manifests_dir"])
        self.logs_dir = Path(cfg["paths"]["logs_dir"])
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # Recherche class_to_idx.json dans logs_dir (mode cluster) puis dans manifests_dir (mode local)
        candidate_maps = [
            self.logs_dir / "class_to_idx.json",
            self.manifests_dir / "class_to_idx.json",
        ]
        class_map_path = next((p for p in candidate_maps if p.exists()), None)
        if class_map_path is None:
            raise FileNotFoundError(
                f"Fichier de correspondance des classes introuvable dans : {[str(p) for p in candidate_maps]}"
            )

        with open(class_map_path, mode="r", encoding="utf-8") as f:
            class_to_idx: dict[str, int] = json.load(f)
        self.idx_to_class = {int(idx): name for name, idx in class_to_idx.items()}
        # Garde-fou : un class_to_idx.json périmé (autre run, cache obsolète) fausserait silencieusement tous les labels
        if sorted(self.idx_to_class) != list(range(len(self.idx_to_class))):
            raise ValueError(f"class_to_idx.json invalide (indices non contigus) : {class_map_path}")

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path.resolve()}")

        payload = torch.load(checkpoint_path, map_location=self.ctx.device, weights_only=False)
        ckpt_epoch = payload.get("epoch", "?")
        ckpt_best_f1 = payload.get("best_metric", -1.0)
        print(
            f"Checkpoint chargé : {checkpoint_path.resolve()} "
            f"(epoch={ckpt_epoch} | best_macro_f1={ckpt_best_f1:.4f})",
            flush=True,
        )

        self.channels_last = bool(cfg.get("train", {}).get("channels_last", True)) and self.ctx.device.type == "cuda"
        self.memory_format = torch.channels_last if self.channels_last else torch.contiguous_format

        model_cfg = payload.get("model_config")
        if isinstance(model_cfg, dict) and model_cfg.get("pretrained"):
            model_cfg = {**model_cfg, "pretrained": False}  # les poids viennent du checkpoint, pas d'internet
        model = build_model(cfg, config_override=model_cfg)
        model = model.to(device=self.ctx.device, memory_format=self.memory_format)
        n_model = model.config.num_classes
        if n_model < len(self.idx_to_class):
            raise ValueError(
                f"Le modèle ne prédit que {n_model} classes alors que {class_map_path} en décrit {len(self.idx_to_class)} : "
                "mapping de classes incohérent avec le checkpoint."
            )
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        self.model = model

        t_cfg = TransformConfig.from_dict(cfg)
        self._norm_mean = (
            torch.tensor(t_cfg.mean, device=self.ctx.device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
        )
        self._norm_inv_std = 1.0 / (
            torch.tensor(t_cfg.std, device=self.ctx.device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
        )

        t_builder = MarineTransformBuilder(t_cfg)
        self.val_transform = t_builder.build_val()
        self.decode_min_side = int(cfg.get("data", {}).get("decode_min_side", t_cfg.image_size))
        self.batch_size = int(cfg.get("train", {}).get("batch_size", 64))
        self.num_workers = int(cfg.get("train", {}).get("num_workers", 4))

    def _prepare_images(self, images: torch.Tensor) -> torch.Tensor:
        """Transfère un lot vers le périphérique cible, normalise uint8 -> float32 et applique channels_last."""
        images = images.to(self.ctx.device, non_blocking=True)
        if images.dtype == torch.uint8:
            images = (images.to(dtype=torch.float32) - self._norm_mean) * self._norm_inv_std
        if self.channels_last:
            images = images.to(memory_format=self.memory_format)
        return images

    def close(self) -> None:
        """Libère proprement le contexte matériel."""
        cleanup_device(self.ctx)

    @torch.no_grad()
    def evaluate_validation(self) -> None:
        """Évalue le modèle sur val.csv (ou le split cluster déterministe) et génère le rapport par espèce."""
        val_csv_path = self.manifests_dir / "val.csv"
        if val_csv_path.exists():
            val_dataset = MarineSpeciesDataset(
                val_csv_path,
                transform=self.val_transform,
                decode_min_side=self.decode_min_side,
            )
            worker_kwargs: dict[str, Any] = (
                {"worker_init_fn": _worker_init_fn, "persistent_workers": False}
                if self.num_workers > 0
                else {}
            )
            loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=(self.ctx.device.type == "cuda"),
                **worker_kwargs,
            )
        else:
            paths_cfg = self.cfg.get("paths", {})
            data_cfg = self.cfg.get("data", {})
            _, loader, _ = create_dataloaders(
                manifests_dir=paths_cfg.get("manifests_dir", "dce_outputs/logs"),
                train_transform=self.val_transform,
                val_transform=self.val_transform,
                loader_cfg=LoaderConfig.from_dict(self.cfg),
                is_distributed=False,
                cluster_mode=True,
                images_dir=paths_cfg.get("images_dir", paths_cfg.get("data_root")),
                val_ratio=float(data_cfg.get("val_ratio", 0.05)),
                seed=int(data_cfg.get("seed", 42)),
                class_map_out_dir=None,
            )

        num_classes = len(self.idx_to_class)
        dev = self.ctx.device
        tp = torch.zeros(num_classes, dtype=torch.long, device=dev)
        pred_count = torch.zeros(num_classes, dtype=torch.long, device=dev)
        target_count = torch.zeros(num_classes, dtype=torch.long, device=dev)
        top1_correct = torch.zeros((), dtype=torch.long, device=dev)
        top5_correct = torch.zeros((), dtype=torch.long, device=dev)
        total = 0
        confusion_pairs: dict[int, Counter[int]] = defaultdict(Counter)

        for images, labels in tqdm(loader, desc="Évaluation [Validation]", unit="batch"):
            images = self._prepare_images(images)
            labels_dev = labels.to(dev, non_blocking=True)
            with self.ctx.autocast():
                logits = self.model(images)

            top5_preds = logits.topk(k=min(5, num_classes), dim=1).indices
            top1_preds = top5_preds[:, 0]

            total += labels_dev.size(0)
            correct_mask = top1_preds == labels_dev
            top1_correct += correct_mask.sum()
            top5_correct += (top5_preds == labels_dev.unsqueeze(1)).any(dim=1).sum()

            tp += torch.bincount(labels_dev[correct_mask], minlength=num_classes)
            pred_count += torch.bincount(top1_preds, minlength=num_classes)
            target_count += torch.bincount(labels_dev, minlength=num_classes)

            wrong_mask = ~correct_mask
            if wrong_mask.any():
                for true_idx, pred_idx in zip(
                    labels_dev[wrong_mask].cpu().tolist(),
                    top1_preds[wrong_mask].cpu().tolist(),
                ):
                    confusion_pairs[true_idx][pred_idx] += 1

        tp_cpu = tp.cpu()
        pred_count_cpu = pred_count.cpu()
        target_count_cpu = target_count.cpu()
        top1_correct_val = int(top1_correct.item())
        top5_correct_val = int(top5_correct.item())

        denom = pred_count_cpu + target_count_cpu
        present = target_count_cpu > 0
        f1_per_class = torch.where(
            denom > 0,
            2.0 * tp_cpu.float() / denom.float(),
            torch.zeros_like(denom, dtype=torch.float32),
        )
        macro_f1 = float(f1_per_class[present].mean().item()) if present.any() else 0.0

        print("\n" + "=" * 72)
        print(f"Échantillons de validation : {total:,}")
        print(f"Exactitude Top-1           : {top1_correct_val / max(1, total):.2%}")
        print(f"Exactitude Top-5           : {top5_correct_val / max(1, total):.2%}")
        print(f"Macro-F1                   : {macro_f1:.4f}")
        print("=" * 72)

        report_path = self.logs_dir / "val_per_class_report.csv"
        rows = []
        for idx in range(num_classes):
            support = int(target_count_cpu[idx].item())
            if support == 0:
                continue
            f1 = float(f1_per_class[idx].item())
            top_mistake = "Aucune"
            if confusion_pairs[idx]:
                mistake_idx, mistake_cnt = confusion_pairs[idx].most_common(1)[0]
                top_mistake = f"{self.idx_to_class[mistake_idx]} ({mistake_cnt})"
            rows.append((self.idx_to_class[idx], support, int(tp_cpu[idx].item()), round(f1, 4), top_mistake))

        rows.sort(key=lambda r: r[3], reverse=True)
        with open(report_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["species", "support", "correct", "f1_score", "most_common_confusion"])
            writer.writerows(rows)

        print("\nTop 5 des espèces les mieux reconnues :")
        for sp, sup, corr, f1, _ in rows[:5]:
            print(f"  - {sp:<32} | F1={f1:.3f} ({corr}/{sup})")

        print("\nTop 5 des espèces les plus confondues (support >= 10) :")
        hard = [r for r in reversed(rows) if r[1] >= 10][:5]
        for sp, sup, corr, f1, mistake in hard:
            print(f"  - {sp:<32} | F1={f1:.3f} ({corr}/{sup}) -> confondue avec {mistake}")

        print(f"\nRapport complet par espèce enregistré dans : {report_path}")

    @torch.no_grad()
    def predict_test(
        self,
        test_dir: Path,
        output_csv: Path,
        header: tuple[str, str] = ("id", "label"),
    ) -> None:
        """Génère le fichier de soumission CSV Kaggle (id, entier de classe) depuis le jeu de test."""
        test_ds = UnlabeledImageDataset(
            test_dir,
            transform=self.val_transform,
            decode_min_side=self.decode_min_side,
        )
        worker_kwargs: dict[str, Any] = (
            {"worker_init_fn": _worker_init_fn, "persistent_workers": False}
            if self.num_workers > 0
            else {}
        )
        loader = DataLoader(
            test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=(self.ctx.device.type == "cuda"),
            **worker_kwargs,
        )

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(list(header))
            for images, image_ids in tqdm(loader, desc="Inférence [Test]", unit="batch"):
                images = self._prepare_images(images)
                with self.ctx.autocast():
                    logits = self.model(images)
                preds = logits.argmax(dim=1).cpu().tolist()
                for img_id, pred_idx in zip(image_ids, preds):
                    writer.writerow([img_id, int(pred_idx)])

        print(f"{len(test_ds):,} prédictions de test enregistrées dans : {output_csv}")


def parse_args() -> argparse.Namespace:
    """Analyse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Évalue un checkpoint Marine iNaturalist.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Chemin du fichier YAML.")
    parser.add_argument("--data-root", type=Path, default=None, help="Surcharge du répertoire racine des données.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Chemin du checkpoint (défaut : checkpoints/<model_name>_best.pt).",
    )
    parser.add_argument("--mode", choices=["val", "test"], default="val", help="Mode d'exécution : val ou test.")
    parser.add_argument("--test-dir", type=Path, default=None, help="Répertoire d'images de test non étiquetées.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Fichier CSV de sortie.")
    parser.add_argument(
        "--csv-header",
        type=str,
        default="id,label",
        help="En-tête des 2 colonnes CSV Kaggle (ex: 'id,label' ou 'imgname,label').",
    )
    return parser.parse_args()


def main() -> None:
    """Point d'entrée principal de l'évaluation et de l'inférence."""
    args = parse_args()
    cfg = load_config(args.config, data_root_override=args.data_root)
    model_name = get_model_name(cfg)
    ckpt = args.checkpoint or (Path(cfg["paths"]["checkpoints_dir"]) / f"{model_name}_best.pt")
    submissions_dir = Path(cfg["paths"].get("submissions_dir", "dce_outputs/submissions"))
    out_csv = args.output_csv or (submissions_dir / "submission.csv")
    cols = tuple(c.strip() for c in args.csv_header.split(",")[:2])
    header = (cols[0], cols[1]) if len(cols) == 2 else ("id", "label")

    evaluator = ModelEvaluator(cfg=cfg, checkpoint_path=ckpt)
    try:
        if args.mode == "val":
            evaluator.evaluate_validation()
        else:
            if args.test_dir is None:
                raise ValueError("L'argument --test-dir est obligatoire lorsque --mode test est sélectionné.")
            evaluator.predict_test(test_dir=args.test_dir, output_csv=out_csv, header=header)
    finally:
        evaluator.close()


if __name__ == "__main__":
    main()