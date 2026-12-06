"""Interface CLI compatible avec submit-slurm.py (train / test + option --cluster)."""

from __future__ import annotations

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import argparse
import importlib.util
from pathlib import Path
import sys


def _load_script_module(module_name: str, rel_path: str):
    """Charge dynamiquement un script depuis scripts/ (ex: 02_train.py, 03_evaluate.py)."""
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / rel_path
    if not script_path.is_file():
        raise FileNotFoundError(f"Script introuvable : {script_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de charger le module depuis {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    """Analyse la commande template `<config> <train|test> [--cluster]` et lance le pipeline."""
    parser = argparse.ArgumentParser(description="Lanceur compatible SLURM pour marine-inaturalist.")
    parser.add_argument("config", type=Path, help="Chemin vers le fichier YAML de configuration.")
    parser.add_argument("mode", choices=["train", "test"], help="Mode d'exécution : train ou test.")
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Active la lecture directe ImageFolder sur le cluster (sans téléchargement ni dataset.bin).",
    )
    parser.add_argument("--data-root", type=Path, default=None, help="Surcharge optionnelle de data_root.")
    parser.add_argument("--epochs", type=int, default=None, help="Surcharge optionnelle du nombre d'epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Surcharge optionnelle du batch_size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Surcharge optionnelle de num_workers.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limite le nombre d'images (test rapide).")
    parser.add_argument("--resume", type=Path, default=None, help="Chemin vers un checkpoint *_last.pt.")
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Charge uniquement les poids d'un checkpoint .pt pour repartir à l'epoch 1.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint à évaluer en mode test.")
    parser.add_argument("--test-dir", type=Path, default=None, help="Dossier d'images test non étiquetées.")
    parser.add_argument("--output-csv", type=Path, default=None, help="CSV de sortie en mode test.")
    parser.add_argument(
        "--csv-header",
        type=str,
        default="id,label",
        help="En-tête des 2 colonnes CSV Kaggle (ex: 'id,label' ou 'imgname,label').",
    )
    args = parser.parse_args()

    if args.mode == "train":
        train_mod = _load_script_module("train_entry", "scripts/02_train.py")
        runner = train_mod.ExperimentRunner(args)
        runner.run()
    elif args.mode == "test":
        eval_mod = _load_script_module("eval_entry", "scripts/03_evaluate.py")
        cfg = eval_mod.load_config(args.config, data_root_override=args.data_root)
        model_name = eval_mod.get_model_name(cfg)
        ckpt = args.checkpoint or (Path(cfg["paths"]["checkpoints_dir"]) / f"{model_name}_best.pt")
        submissions_dir = Path(cfg["paths"].get("submissions_dir", "dce_outputs/submissions"))
        out_csv = args.output_csv or (submissions_dir / "submission.csv")
        cols = tuple(c.strip() for c in args.csv_header.split(",")[:2])
        header = (cols[0], cols[1]) if len(cols) == 2 else ("id", "label")

        evaluator = eval_mod.ModelEvaluator(cfg=cfg, checkpoint_path=ckpt)
        try:
            if args.test_dir is not None:
                evaluator.predict_test(test_dir=args.test_dir, output_csv=out_csv, header=header)
            else:
                evaluator.evaluate_validation()
        finally:
            evaluator.close()


if __name__ == "__main__":
    main()