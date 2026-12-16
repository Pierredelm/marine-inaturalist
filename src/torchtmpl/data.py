"""Datasets PyTorch et fabrique de DataLoaders multi-plateformes (Windows, macOS, Linux DDP)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import gc
import io
import json
import os
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler


@dataclass(frozen=True, slots=True)
class SampleRecord:
    """Enregistrement immuable et compact (slots=True) décrivant un échantillon du manifeste."""

    image_path: Path
    species: str
    label: int
    byte_offset: int = -1  # Décalage en octets dans dataset.bin (-1 si lecture directe sur disque)
    byte_length: int = -1  # Taille en octets dans dataset.bin


@dataclass(frozen=True)
class LoaderConfig:
    """Paramètres d'exécution des DataLoaders d'entraînement et de validation."""

    batch_size: int = 64
    num_workers: int = 4
    prefetch_factor: int = 2
    pin_memory: bool = True
    decode_min_side: int = 224

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> LoaderConfig:
        """Instancie LoaderConfig depuis le dictionnaire de configuration YAML."""
        train_cfg = cfg.get("train", {})
        data_cfg = cfg.get("data", {})
        image_size = int(data_cfg.get("image_size", 224))
        return cls(
            batch_size=int(train_cfg.get("batch_size", 64)),
            num_workers=int(train_cfg.get("num_workers", 4)),
            prefetch_factor=int(train_cfg.get("prefetch_factor", 2)),
            pin_memory=torch.cuda.is_available(),
            decode_min_side=int(data_cfg.get("decode_min_side", image_size)),
        )


def _worker_init_fn(worker_id: int) -> None:
    """Limite chaque worker DataLoader à 1 thread CPU (évite la contention OpenCV/BLAS/PyTorch)."""
    torch.set_num_threads(1)
    try:
        import cv2

        cv2.setNumThreads(0)
    except ImportError:
        pass


def is_local_dataset_present(manifests_dir: str | Path) -> bool:
    """Vérifie si les manifestes locaux (train.csv et val.csv) existent déjà et sont non vides."""
    root = Path(manifests_dir)
    train_csv = root / "train.csv"
    val_csv = root / "val.csv"
    return (
        train_csv.is_file()
        and val_csv.is_file()
        and train_csv.stat().st_size > 0
        and val_csv.stat().st_size > 0
    )


def is_cluster_dataset_present(images_dir: str | Path) -> bool:
    """Vérifie rapidement via os.scandir si le répertoire ImageFolder monté sur le cluster existe."""
    root = Path(images_dir)
    if not root.is_dir():
        return False
    with os.scandir(root) as it:
        for entry in it:
            if entry.is_dir(follow_symlinks=True) and not entry.name.startswith("."):
                return True
    return False


def _pack_paths_and_labels(
    rel_paths: list[str],
    raw_labels: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compacte les chemins et labels en tableaux NumPy contigus sans objets Python par échantillon."""
    n = len(rel_paths)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    encoded_chunks: list[bytes] = []
    pos = 0
    for i, p in enumerate(rel_paths):
        b = p.encode("utf-8")
        encoded_chunks.append(b)
        pos += len(b)
        offsets[i + 1] = pos

    joined = b"".join(encoded_chunks)
    del encoded_chunks
    paths_buf = np.frombuffer(joined, dtype=np.uint8).copy()
    del joined
    labels = np.asarray(raw_labels, dtype=np.int32)
    gc.collect()
    return paths_buf, offsets, labels


def _stratified_subset_indices(dataset: Dataset, target_size: int, seed: int) -> list[int]:
    """Sélectionne un sous-ensemble couvrant équitablement toutes les espèces du dataset."""
    if hasattr(dataset, "labels") and getattr(dataset, "labels") is not None:
        labels_arr = np.asarray(getattr(dataset, "labels"), dtype=np.int64)
    elif hasattr(dataset, "samples") and getattr(dataset, "samples") is not None:
        samples = getattr(dataset, "samples")
        labels_arr = np.asarray(
            [int(s.label) if hasattr(s, "label") else int(s[1]) for s in samples],
            dtype=np.int64,
        )
    else:
        total = len(dataset)  # type: ignore[arg-type]
        rng = np.random.default_rng(seed)
        return rng.choice(total, size=min(total, target_size), replace=False).tolist()

    total = int(len(labels_arr))
    if target_size >= total:
        return list(range(total))

    order = np.argsort(labels_arr, kind="stable")
    sorted_labels = labels_arr[order]
    _, start_idx, counts = np.unique(sorted_labels, return_index=True, return_counts=True)
    num_classes = int(len(counts))

    # Répartition équilibrée (water-filling) : garantit des exemples pour chacune des 2 185 espèces
    sort_by_count = np.argsort(counts)
    quotas = np.zeros(num_classes, dtype=np.int64)
    remaining_budget = int(target_size)
    for rank_idx, cls_pos in enumerate(sort_by_count):
        classes_left = num_classes - rank_idx
        fair_share = remaining_budget // classes_left
        take = min(int(counts[cls_pos]), fair_share)
        quotas[cls_pos] = take
        remaining_budget -= take

    if remaining_budget > 0:
        for cls_pos in sort_by_count[::-1]:
            if remaining_budget <= 0:
                break
            spare = int(counts[cls_pos]) - int(quotas[cls_pos])
            if spare > 0:
                add = min(spare, remaining_budget)
                quotas[cls_pos] += add
                remaining_budget -= add

    rng = np.random.default_rng(seed)
    chosen_chunks: list[np.ndarray] = []
    for cls_pos in range(num_classes):
        q = int(quotas[cls_pos])
        if q <= 0:
            continue
        s = int(start_idx[cls_pos])
        c = int(counts[cls_pos])
        cls_indices = order[s : s + c]
        if q >= c:
            chosen_chunks.append(cls_indices)
        else:
            chosen_chunks.append(rng.choice(cls_indices, size=q, replace=False))

    selected = np.concatenate(chosen_chunks)
    rng.shuffle(selected)
    return selected.tolist()


class BaseManifestDataset(Dataset, ABC):
    """Classe de base abstraite pour les datasets indexés par un manifeste CSV."""

    def __init__(
        self,
        manifest_path: str | Path,
        transform: A.Compose | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Fichier manifeste introuvable : {self.manifest_path.resolve()}")

        self.transform = transform
        self.samples: list[SampleRecord] = self._parse_manifest()

    def _parse_manifest(self) -> list[SampleRecord]:
        """Lit le fichier CSV (train.csv ou val.csv) et construit la liste des SampleRecord."""
        records: list[SampleRecord] = []
        with open(self.manifest_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(
                    SampleRecord(
                        image_path=Path(row["image_path"]),
                        species=row["species"],
                        label=int(row["label"]),
                        byte_offset=int(row["byte_offset"]) if row.get("byte_offset") else -1,
                        byte_length=int(row["byte_length"]) if row.get("byte_length") else -1,
                    )
                )
        return records

    def __len__(self) -> int:
        return len(self.samples)

    @abstractmethod
    def _load_image(self, record: SampleRecord) -> np.ndarray:
        """Charge une image sous forme de tableau NumPy uint8 RGB de dimensions (H, W, C)."""

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.samples[idx]
        image = self._load_image(record)

        if self.transform is not None:
            image_tensor = self.transform(image=image)["image"]
        else:
            # Repli propre si aucune transformation Albumentations n'est fournie
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        label_tensor = torch.tensor(record.label, dtype=torch.long)
        return image_tensor, label_tensor


class MarineSpeciesDataset(BaseManifestDataset):
    """Dataset d'espèces marines supportant la lecture sur disque et les archives binaires dataset.bin."""

    def __init__(
        self,
        manifest_path: str | Path,
        transform: A.Compose | None = None,
        decode_min_side: int = 224,
    ) -> None:
        # decode_min_side doit rester >= image_size (224 par défaut) afin que le décodage
        # rapide JPEG ne produise jamais une image plus petite que la cible du warp.
        self.decode_min_side = decode_min_side
        super().__init__(manifest_path, transform)
        self._data_root = self.manifest_path.parent.parent
        candidate_shard = self._data_root / "dataset.bin"
        self.shard_path: Path | None = candidate_shard if candidate_shard.exists() else None
        self._shard_fh: io.BufferedReader | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Garantit la sérialisation propre du dataset lors du spawn des workers (Windows/macOS)."""
        state = self.__dict__.copy()
        state["_shard_fh"] = None
        return state

    def __del__(self) -> None:
        """Ferme proprement le descripteur de fichier binaire à la destruction du worker."""
        if getattr(self, "_shard_fh", None) is not None:
            try:
                self._shard_fh.close()
            except Exception:
                pass

    def _resolve_image_path(self, record: SampleRecord) -> Path:
        """Résout le chemin de l'image de manière portable entre Windows, macOS et Linux."""
        if record.image_path.exists():
            return record.image_path
        normalized_name = Path(str(record.image_path).replace("\\", "/")).name
        fallback_path = self._data_root / "images" / record.species / normalized_name
        return fallback_path

    def _decode_pil(self, img: Image.Image) -> np.ndarray:
        """Décode une image PIL en tableau NumPy RGB uint8 avec sous-échantillonnage JPEG optionnel."""
        if self.decode_min_side > 0:
            # Mode draft libjpeg : décode directement à l'échelle 1/2, 1/4 ou 1/8 tout en
            # garantissant des dimensions >= decode_min_side. Sans effet sur les formats non-JPEG.
            img.draft("RGB", (self.decode_min_side, self.decode_min_side))
        if img.mode != "RGB":
            img = img.convert("RGB")
        return np.array(img, dtype=np.uint8)

    def _load_image(self, record: SampleRecord) -> np.ndarray:
        """Charge l'image depuis dataset.bin si disponible, sinon depuis le système de fichiers."""
        if self.shard_path is not None and record.byte_offset >= 0 and record.byte_length > 0:
            if self._shard_fh is None:
                self._shard_fh = open(self.shard_path, mode="rb")  # Un seul descripteur par worker
            self._shard_fh.seek(record.byte_offset)
            raw = self._shard_fh.read(record.byte_length)
            with Image.open(io.BytesIO(raw)) as img:
                return self._decode_pil(img)

        resolved_path = self._resolve_image_path(record)
        with Image.open(resolved_path) as img:
            return self._decode_pil(img)


class ClusterImageFolderDataset(Dataset):
    """Dataset direct sur arborescence ImageFolder du cluster (sans manifestes ni dataset.bin)."""

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}

    def __init__(
        self,
        samples: list[tuple[str, int]] | None = None,
        transform: A.Compose | None = None,
        decode_min_side: int = 224,
        io_threads: int = 8,
        paths_buf: np.ndarray | None = None,
        offsets: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        indices: np.ndarray | None = None,
        root_prefix: str = "",
    ) -> None:
        if paths_buf is not None and offsets is not None and labels is not None:
            self.paths_buf = paths_buf
            self.offsets = offsets
            self.all_labels = labels
        elif samples is not None:
            rel_paths = [p for p, _ in samples]
            raw_labels = [int(lbl) for _, lbl in samples]
            self.paths_buf, self.offsets, self.all_labels = _pack_paths_and_labels(rel_paths, raw_labels)
            del rel_paths, raw_labels
            gc.collect()
        else:
            raise ValueError("ClusterImageFolderDataset requiert soit (paths_buf, offsets, labels), soit samples.")

        self.indices = indices
        self.root_prefix = root_prefix if (not root_prefix or root_prefix.endswith("/")) else f"{root_prefix}/"
        self.transform = transform
        self.decode_min_side = decode_min_side
        self.io_threads = max(1, io_threads)
        self._io_pool: ThreadPoolExecutor | None = None
        Image.init()  # Pré-initialise les codecs PIL avant toute exécution multi-thread

    @property
    def labels(self) -> np.ndarray:
        """Retourne le vecteur d'étiquettes de ce sous-ensemble (train ou val)."""
        if self.indices is not None:
            return self.all_labels[self.indices]
        return self.all_labels

    def __getstate__(self) -> dict[str, Any]:
        """Exclut le ThreadPoolExecutor lors de la sérialisation vers les workers DataLoader."""
        state = self.__dict__.copy()
        state["_io_pool"] = None
        return state

    def __del__(self) -> None:
        """Ferme proprement le pool de threads I/O à la destruction du worker."""
        if getattr(self, "_io_pool", None) is not None:
            try:
                self._io_pool.shutdown(wait=False)
            except Exception:
                pass

    def _get_io_pool(self) -> ThreadPoolExecutor:
        """Instancie paresseusement le pool de lecture NFS à l'intérieur du processus worker."""
        if self._io_pool is None:
            self._io_pool = ThreadPoolExecutor(
                max_workers=self.io_threads,
                thread_name_prefix="nfs-io",
            )
        return self._io_pool

    def __len__(self) -> int:
        return int(len(self.indices)) if self.indices is not None else int(len(self.all_labels))

    def _get_path_and_label(self, idx: int) -> tuple[str, int]:
        """Décode à la volée le chemin UTF-8 depuis paths_buf sans Copy-on-Write entre workers."""
        sample_idx = int(self.indices[idx]) if self.indices is not None else idx
        start = int(self.offsets[sample_idx])
        end = int(self.offsets[sample_idx + 1])
        rel_path = self.paths_buf[start:end].tobytes().decode("utf-8")
        full_path = f"{self.root_prefix}{rel_path}" if self.root_prefix else rel_path
        return full_path, int(self.all_labels[sample_idx])

    def _fetch_and_decode(self, idx: int) -> tuple[np.ndarray, int]:
        """Lit un fichier compressé en un seul appel NFS et le décode en NumPy RGB uint8 (GIL relâché)."""
        image_path, label = self._get_path_and_label(idx)

        # Lit le fichier compressé en un seul appel contigu sur NFS (réduit les aller-retours RPC)
        with open(image_path, "rb") as f:
            raw_bytes = f.read()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            if self.decode_min_side > 0:
                img.draft("RGB", (self.decode_min_side, self.decode_min_side))
            if img.mode != "RGB":
                img = img.convert("RGB")
            arr = np.array(img, dtype=np.uint8)

        return arr, label

    def _apply_transform(self, arr: np.ndarray, label: int) -> tuple[torch.Tensor, int]:
        """Applique les augmentations Albumentations dans le thread principal du worker."""
        if self.transform is not None:
            image_tensor = self.transform(image=arr)["image"]
        else:
            image_tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
        return image_tensor, label

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        arr, label = self._fetch_and_decode(idx)
        return self._apply_transform(arr, label)

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, int]]:
        """Précharge et décode un batch complet en parallèle sur NFS (appelé par PyTorch DataLoader)."""
        if self.io_threads <= 1 or len(indices) <= 1:
            return [self[idx] for idx in indices]

        decoded_batch = list(self._get_io_pool().map(self._fetch_and_decode, indices))
        return [self._apply_transform(arr, label) for arr, label in decoded_batch]


def _scan_cluster_imagefolder(
    images_dir: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    max_samples: int | None = None,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Parcourt rapidement <images_dir>/<espece> via os.scandir (sans appels stat() NFS coûteux)."""
    root = Path(images_dir)
    root_str = str(root)
    cache_path = Path(cache_dir) / "cluster_index_cache.json" if cache_dir is not None else None

    # 1. Recharge l'index complet depuis dce_outputs/logs/cluster_index_cache.json s'il existe déjà
    if cache_path is not None and cache_path.is_file() and cache_path.stat().st_size > 0:
        print(f"[Mode Cluster] Chargement de l'index en cache : {cache_path}", flush=True)
        with open(cache_path, mode="r", encoding="utf-8") as f:
            cached = json.load(f)
        class_to_idx: dict[str, int] = cached["class_to_idx"]
        raw_samples = cached["samples"]
        del cached
        gc.collect()

        n = len(raw_samples)
        offsets = np.empty(n + 1, dtype=np.int64)
        labels = np.empty(n, dtype=np.int32)
        offsets[0] = 0
        encoded_chunks: list[bytes] = []
        pos = 0
        for i, item in enumerate(raw_samples):
            b = item[0].encode("utf-8")
            encoded_chunks.append(b)
            pos += len(b)
            offsets[i + 1] = pos
            labels[i] = int(item[1])
        del raw_samples
        gc.collect()

        joined = b"".join(encoded_chunks)
        del encoded_chunks
        paths_buf = np.frombuffer(joined, dtype=np.uint8).copy()
        del joined
        gc.collect()
    else:
        if not is_cluster_dataset_present(root):
            raise FileNotFoundError(
                f"[Mode Cluster] Répertoire d'images introuvable ou vide : {root.resolve()}"
            )

        with os.scandir(root) as it:
            class_names = sorted(
                entry.name
                for entry in it
                if entry.is_dir(follow_symlinks=True) and not entry.name.startswith(".")
            )
        class_to_idx = {name: idx for idx, name in enumerate(class_names)}

        print(
            f"[Mode Cluster] Scan complet de {len(class_names)} dossiers d'espèces dans {root}...",
            flush=True,
        )

        rel_records: list[tuple[str, int]] = []
        valid_exts = ClusterImageFolderDataset.IMAGE_EXTS

        for i, cname in enumerate(class_names):
            label = class_to_idx[cname]
            cpath = f"{root_str}/{cname}"
            with os.scandir(cpath) as fit:
                for fentry in fit:
                    if fentry.is_file(follow_symlinks=True):
                        ext = os.path.splitext(fentry.name)[1].lower()
                        if ext in valid_exts:
                            rel_records.append((f"{cname}/{fentry.name}", label))

            if (i + 1) % 250 == 0:
                print(
                    f"  ... {i + 1}/{len(class_names)} dossiers parcourus ({len(rel_records):,} images)",
                    flush=True,
                )

        # Sauvegarde l'index complet dans dce_outputs/logs/ pour accélérer tous les prochains runs
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, mode="w", encoding="utf-8") as f:
                json.dump({"class_to_idx": class_to_idx, "samples": rel_records}, f, ensure_ascii=False)
            print(f"[Mode Cluster] Index sauvegardé dans {cache_path} ({len(rel_records):,} images).", flush=True)

        paths_buf, offsets, labels = _pack_paths_and_labels(
            [r[0] for r in rel_records],
            [r[1] for r in rel_records],
        )
        del rel_records
        gc.collect()

    total_samples = int(len(labels))
    if total_samples == 0:
        raise RuntimeError(f"[Mode Cluster] Aucune image valide trouvée dans : {root.resolve()}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_samples)
    val_count = max(1, int(total_samples * val_ratio))
    val_indices = np.ascontiguousarray(perm[:val_count], dtype=np.int64)
    train_indices = np.ascontiguousarray(perm[val_count:], dtype=np.int64)
    del perm
    gc.collect()
    return root_str, paths_buf, offsets, labels, train_indices, val_indices, class_to_idx


def create_dataloaders(
    manifests_dir: str | Path,
    train_transform: A.Compose,
    val_transform: A.Compose,
    loader_cfg: LoaderConfig,
    is_distributed: bool = False,
    cluster_mode: bool = False,
    images_dir: str | Path | None = None,
    val_ratio: float = 0.2,
    seed: int = 42,
    class_map_out_dir: str | Path | None = None,
    max_samples: int | None = None,
) -> tuple[DataLoader, DataLoader, int | None]:
    """Instancie les DataLoaders d'entraînement et de validation (local binaires ou cluster ImageFolder)."""
    detected_num_classes: int | None = None

    if cluster_mode:
        target_dir = images_dir or manifests_dir
        root_prefix, paths_buf, offsets, labels, train_indices, val_indices, class_to_idx = _scan_cluster_imagefolder(
            images_dir=target_dir,
            val_ratio=val_ratio,
            seed=seed,
            cache_dir=class_map_out_dir,
            max_samples=max_samples,
        )
        detected_num_classes = len(class_to_idx)

        # Sauvegarde optionnelle de class_to_idx.json dans logs_dir pour scripts/03_evaluate.py
        if class_map_out_dir is not None:
            out_dir = Path(class_map_out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            map_path = out_dir / "class_to_idx.json"
            if not map_path.exists():
                with open(map_path, mode="w", encoding="utf-8") as f:
                    json.dump(class_to_idx, f, indent=2, ensure_ascii=False)

        train_dataset: Dataset = ClusterImageFolderDataset(
            transform=train_transform,
            decode_min_side=loader_cfg.decode_min_side,
            paths_buf=paths_buf,
            offsets=offsets,
            labels=labels,
            indices=train_indices,
            root_prefix=root_prefix,
        )
        val_dataset: Dataset = ClusterImageFolderDataset(
            transform=val_transform,
            decode_min_side=loader_cfg.decode_min_side,
            paths_buf=paths_buf,
            offsets=offsets,
            labels=labels,
            indices=val_indices,
            root_prefix=root_prefix,
        )
    else:
        manifests_root = Path(manifests_dir)
        if not is_local_dataset_present(manifests_root):
            raise FileNotFoundError(
                f"Manifestes locaux introuvables dans {manifests_root.resolve()}. "
                "Exécutez d'abord scripts/01_telecharger_et_couper.py (et 01b_pack_shard.py) ou passez --cluster."
            )

        train_dataset = MarineSpeciesDataset(
            manifest_path=manifests_root / "train.csv",
            transform=train_transform,
            decode_min_side=loader_cfg.decode_min_side,
        )
        val_dataset = MarineSpeciesDataset(
            manifest_path=manifests_root / "val.csv",
            transform=val_transform,
            decode_min_side=loader_cfg.decode_min_side,
        )

    # Sous-échantillonnage stratifié sur toutes les classes pour les runs réduits (--max-samples)
    if max_samples is not None and max_samples > 0:
        train_limit = min(len(train_dataset), max_samples)
        val_limit = min(len(val_dataset), max(loader_cfg.batch_size, max_samples // 5))
        train_sub_idx = _stratified_subset_indices(train_dataset, train_limit, seed=seed)
        val_sub_idx = _stratified_subset_indices(val_dataset, val_limit, seed=seed + 1)
        train_dataset = Subset(train_dataset, train_sub_idx)
        val_dataset = Subset(val_dataset, val_sub_idx)

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if is_distributed else None

    train_worker_kwargs: dict[str, Any] = (
        {
            "persistent_workers": True,
            "prefetch_factor": loader_cfg.prefetch_factor,
            "worker_init_fn": _worker_init_fn,
        }
        if loader_cfg.num_workers > 0
        else {}
    )
    val_worker_kwargs: dict[str, Any] = (
        {
            "persistent_workers": False,
            "prefetch_factor": loader_cfg.prefetch_factor,
            "worker_init_fn": _worker_init_fn,
        }
        if loader_cfg.num_workers > 0
        else {}
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=loader_cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=loader_cfg.num_workers,
        pin_memory=loader_cfg.pin_memory,
        drop_last=True,
        **train_worker_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=loader_cfg.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=loader_cfg.num_workers,
        pin_memory=loader_cfg.pin_memory,
        drop_last=False,
        **val_worker_kwargs,
    )
    return train_loader, val_loader, detected_num_classes