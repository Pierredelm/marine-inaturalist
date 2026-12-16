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
from pathlib import Path


def main() -> None:
    """Analyse la commande template `<config> <train|test> [--cluster]` et lance le pipeline."""
    parser = argparse.ArgumentParser(description="Lanceur compatible SLURM pour marine-inaturalist.")
    parser.add_argument("config", type=Path, help="Fichier YAML de configuration, ou dossier de run logs/<modèle>_<i>/ (mode test).")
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
        "--run-dir",
        type=Path,
        default=None,
        help="Dossier de run imposé ; s'il contient déjà un *_last.pt, l'entraînement y reprend (jobs enchaînés).",
    )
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
        from torchtmpl.train import ExperimentRunner

        ExperimentRunner(args).run()
    elif args.mode == "test":
        from torchtmpl import evaluate as eval_mod

        run_dir = args.config if args.config.is_dir() else None
        cfg = eval_mod.load_config(
            run_dir / "config.yaml" if run_dir else args.config, data_root_override=args.data_root
        )
        if run_dir is not None:  # config = dossier de run : on y lit poids et class_to_idx.json
            cfg["paths"]["logs_dir"] = cfg["paths"]["checkpoints_dir"] = str(run_dir.resolve())
        model_name = eval_mod.get_model_name(cfg)
        ckpt = args.checkpoint or (Path(cfg["paths"]["checkpoints_dir"]) / f"{model_name}_best.pt")
        submissions_dir = Path(cfg["paths"].get("submissions_dir", "dce_outputs/submissions"))
        out_csv = args.output_csv or ((run_dir / "submission.csv") if run_dir else (submissions_dir / "submission.csv"))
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