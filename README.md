# marine-inaturalist — Challenge 3MD4040 (CentraleSupélec Metz)

Classification de 2 185 espèces marines (photos iNaturalist), métrique Macro-F1.
Code organisé selon le template du cours ([pytorch_template_code](https://github.com/jeremyfix/pytorch_template_code)) : paquet `torchtmpl`, un dossier unique par run, `submit-slurm.py` pour le cluster DCE.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install .            # ou pip install -e ".[dev]" pour développer
```

## Commandes

Entraînement (le chemin des données est dans la config, ou `--data-root`) :

```bash
python -m torchtmpl.main configs/cluster.yaml train --cluster
# multi-GPU : torchrun --nproc_per_node=N -m torchtmpl.main configs/cluster.yaml train --cluster
```

Chaque run crée `logs/<modèle>_<i>/` (ou `dce_outputs/logs/...` avec `cluster.yaml`) contenant :
`config.yaml`, `summary.txt` (commande, **commit git**, machine, job SLURM, config, architecture), `metrics.csv`, `class_to_idx.json` et les checkpoints `*_best.pt` / `*_last.pt`.

Test / soumission Kaggle (CSV `id,label`) :

```bash
python -m torchtmpl.main dce_outputs/logs/convolutional_resnet_0 test --cluster \
    --test-dir /mounts/datasets/datasets/2026-iNaturalist/test \
    --output-csv submission.csv
```

Options utiles de `train` : `--epochs`, `--batch-size`, `--num-workers`, `--max-samples` (essai rapide), `--resume <last.pt>`, `--init-from <best.pt>`.

## Cluster DCE (Slurm)

```bash
python submit-slurm.py configs/cluster.yaml     # exige un dépôt git propre ; lance le commit courant
```

Le script copie le code, fait `git checkout <commit>`, crée un venv, `pip install .`, puis lance l'entraînement.

## Structure

```
src/torchtmpl/
  main.py          point d'entrée  <config|dossier_de_run> <train|test>
  train.py         orchestration d'un run (données, modèle, dossier de run)
  trainer.py       boucle d'entraînement (AMP, DDP, logit-adjusted CE, checkpoints)
  optim.py         loss, AdamW, scheduler warmup + cosinus, ajustement logit
  evaluate.py      validation et prédictions test
  data.py, transforms.py, metrics.py, checkpoint.py, logger.py, device.py, config.py, utils.py
  models/          @register_model : convolutional_resnet (ConvNeXt maison), cnn_rnn
                   python -m torchtmpl.models  -> vérifie tous les modèles
configs/           YAML (cluster.yaml = config du cluster)
scripts/           préparation locale des données (hors cluster)
tests/             pytest (python -m pytest)
EXPERIMENTS.md     journal d'expériences (à tenir à jour à chaque run)
```

## Développement

```bash
ruff check . && python -m pytest
```

Ajouter un modèle : créer `src/torchtmpl/models/<nom>.py` avec une classe décorée `@register_model("<nom>")` ; il est découvert automatiquement.

L'ancien README détaillé (pipeline local, Docker) est conservé dans l'historique git.
