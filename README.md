# ARCHITECTURE DU PROJET : CLASSIFICATION D'ESPÈCES MARINES (MARINE-INATURALIST)

1. **Configuration (`configs/`)** : isole tous les paramètres d'expérience (chemins, hyperparamètres, choix de l'architecture) du code source Python (`default.yaml`, `beefy_cnn.yaml`, `cluster.yaml`).
2. **Bibliothèque interne (`src/`)** : regroupe les composants réutilisables, découpés par domaine fonctionnel (`data`, `models`, `training`, `utils`).
3. **Points d'entrée (`scripts/` & `torchtmpl/`)** : orchestrent l'exécution complète du pipeline en local (`python -m scripts.<nom>`) comme sur le cluster HPC DCE (`python -m torchtmpl.main configs/cluster.yaml <train|test> --cluster`).

Toujours exécuter les scripts depuis la racine du dépôt afin de résoudre proprement les imports `src.*` sur Windows, macOS et Linux.

---

## 0. INSTALLATION

### En local (Windows, macOS, Linux)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate

# PyTorch d'abord (choisir la variante CUDA/CPU adaptée sur pytorch.org), puis le projet
pip install torch torchvision
pip install -e ".[dev]"              # dépendances du projet + pytest + ruff
```

### Sur le cluster HPC DCE (environnement éphémère sur NVMe local `$TMPDIR`)

Les nœuds de calcul DCE disposent d'un disque NVMe local ultra-rapide (`$TMPDIR`) nettoyé automatiquement en fin de job :

```bash
cd ~/marine-inaturalist
python3 -m venv $TMPDIR/venv
source $TMPDIR/venv/bin/activate
python -m pip install .
```

`pip install -e .` (ou `pip install .`) installe uniquement les dépendances d'exécution ; l'extra `[dev]` ajoute les outils de test et de lint.

---

## 1. VUE D'ENSEMBLE DES GRANDS DOSSIERS

* **`configs/`** : contient les fichiers de configuration au format YAML (`default.yaml` pour l'architecture hybride `cnn_rnn`, `beefy_cnn.yaml` pour `convolutional_resnet` de type ConvNeXt, et `cluster.yaml` optimisé pour le jeu complet `/mounts/datasets/datasets/2026-iNaturalist` sur DCE).
* **`torchtmpl/`** : interface CLI unifiée (`torchtmpl/main.py`) compatible avec `submit-slurm.py` (`<config> <train|test> [--cluster]`).
* **`scripts/`** : contient les scripts exécutables en ligne de commande (`python -m scripts.<nom>`). Chaque script correspond à une étape autonome du cycle de vie du projet.
* **`src/data/`** : gère la lecture directe `ImageFolder` sur cluster (`ClusterImageFolderDataset` avec pré-lecture multi-threadée), l'accès au disque local ou à l'archive binaire `dataset.bin`, le décodage JPEG rapide (`draft`) et le redimensionnement complet (*warp* `224x224`).
* **`src/models/`** : contient la définition des architectures de réseaux de neurones entraînées depuis zéro et un registre dynamique permettant de sélectionner un modèle depuis le YAML.
* **`src/training/`** : encapsule la mécanique d'apprentissage (boucle d'optimisation AdamW, précision mixte AMP `bfloat16`/`float16`, planificateur cosinus avec *warmup*, écrêtage de gradients et suivi temps réel `loss` / `gn` / `lr`).
* **`tests/`** : tests `pytest` (métriques, registre de modèles, configuration, lecture disque vs `dataset.bin`, entraînement de bout en bout sur CPU avec un mini-jeu de données factice).
* **`.github/workflows/`** : intégration continue GitHub Actions (`ci.yml` : lint + tests ; `docker.yml` : vérification optionnelle de la construction de l'image).
* **`Dockerfile`** : image optionnelle (preuve de concept) pour lancer le projet dans un conteneur.
* **`src/utils/`** : regroupe les outils transverses d'infrastructure (détection matérielle CUDA/MPS/DDP/CPU, sauvegarde atomique des checkpoints, lecture de configuration et journalisation).

---

## 2. DÉTAIL DES MODULES, CLASSES ET FONCTIONS

### A. Configuration : `configs/`

* **`configs/default.yaml`**, **`configs/beefy_cnn.yaml`** & **`configs/cluster.yaml`** :
  * `paths` : répertoires des données brutes (`/mounts/datasets/datasets/2026-iNaturalist/train` sur cluster), des manifestes (`train.csv`, `val.csv`, `class_to_idx.json`), des sauvegardes (`checkpoints`), des journaux (`logs`) et des soumissions (`submissions`).
  * `data` : nombre de classes (`2185` espèces), ratio de validation (`val_ratio: 0.20`), dimension cible des images (`image_size: 224`), cible de décodage JPEG (`decode_min_side: 224`) et graine aléatoire (`seed`).
  * `model` : nom de l'architecture enregistrée (`model.name`) et hyperparamètres structurels propres au réseau (`base_channels: 96`, `dropout: 0.1`).
  * `train` : nombre d'epochs, taille de lot (`batch_size: 192` sur cluster), travailleurs DataLoader (`num_workers: 8`, `prefetch_factor: 8`), taux d'apprentissage (`lr`), *warmup*, régularisation (`weight_decay`), précision mixte (`use_amp`) et format mémoire (`channels_last`).

### B. Points d'entrée : `torchtmpl/` & `scripts/`

* **`torchtmpl/main.py`** : point d'entrée principal `python -m torchtmpl.main <config> <train|test> [--cluster]` acceptant toutes les surcharges CLI (`--epochs`, `--batch-size`, `--num-workers`, `--max-samples`, `--resume`, `--checkpoint`, `--test-dir`, `--output-csv`, `--csv-header`).
* **`scripts/00_inspecter_cles.py`** : audite le fichier `train_keys.txt` (nombre total d'images, répartition des espèces, extensions) et vérifie le téléchargement d'un échantillon depuis AWS S3.
* **`scripts/01_telecharger_et_couper.py`** : télécharge un échantillon stratifié en parallèle (`ThreadPoolExecutor`), convertit proprement toutes les images en JPEG RGB et génère `train.csv`, `val.csv` et `class_to_idx.json` sans fuite de données lors des ajouts incrémentaux.
* **`scripts/01b_pack_shard.py`** : compacte optionnellement les fichiers JPEG dans un fichier binaire contigu (`dataset.bin`) et met à jour les décalages (`byte_offset`, `byte_length`) dans les manifestes CSV afin d'éliminer la latence d'ouverture de millions de petits fichiers.
* **`scripts/02_train.py`** :
  * `seed_everything(seed)` : fixe l'état des générateurs aléatoires (Python, NumPy, PyTorch CPU/CUDA) et active cuDNN benchmark ainsi que les Tensor Cores TF32 sur GPU NVIDIA RTX.
  * `CudaPrefetcher` : précharge de manière asynchrone le lot suivant en VRAM sur un flux CUDA secondaire pendant que le GPU calcule le lot courant.
  * `ExperimentRunner` : charge la configuration YAML, applique les surcharges CLI (`--cluster`, `--max-samples`, `--epochs`, `--batch-size`, `--num-workers`, `--resume`), instancie le modèle via `build_model` et lance `MarineTrainer.fit`.
* **`scripts/03_evaluate.py`** :
  * `UnlabeledImageDataset` : parcourt récursivement un répertoire d'images sans étiquettes pour l'inférence finale.
  * `ModelEvaluator.evaluate_validation()` : recharge un checkpoint, évalue le modèle sur `val.csv` (Top-1, Top-5, Macro-F1) et génère `logs/val_per_class_report.csv`.
  * `ModelEvaluator.predict_test()` : produit le fichier `submission.csv` sur le jeu de test (`/mounts/datasets/datasets/2026-iNaturalist/test`).

### C. Données et prétraitement : `src/data/`

* **`src/data/transforms.py`** :
  * `TransformConfig` : dataclass extrayant `image_size` (`224`) depuis le YAML.
  * `MarineTransformBuilder` : construit les pipelines `build_train()` et `build_val()` autour d'un **redimensionnement complet (*warp*) `A.Resize(224, 224)`**. Ce choix évite de couper les extrémités morphologiques (nageoires, queues, tentacules, corps allongés) comme le ferait un recadrage (*crop*).
* **`src/data/dataset.py`** :
  * `SampleRecord` : enregistrement immuable et compact (`@dataclass(frozen=True, slots=True)`).
  * `MarineSpeciesDataset` : lit les manifestes CSV de manière portable entre Windows, macOS et Linux, exploite le mode `Image.draft()` de `libjpeg` et bascule automatiquement sur `dataset.bin` s'il est présent.
  * `ClusterImageFolderDataset` : indexe directement la hiérarchie `/mounts/datasets/datasets/2026-iNaturalist/train/<espece>/*.jpg` (~6,1M d'images sur 2 185 classes) avec pré-lecture NFS parallèle (`ThreadPoolExecutor`) et séparation déterministe train/val (80/20).
  * `create_dataloaders()` : instancie les `DataLoader` avec `DistributedSampler` automatique en environnement DDP multi-GPU.

### D. Architectures de réseaux : `src/models/`

* **`src/models/__init__.py`** : définit `BaseVisionClassifier`, le décorateur `@register_model`, la fabrique `build_model(cfg)` et la découverte automatique des modules `_auto_discover_models()`.
* **`src/models/cnn_rnn.py`** (`model.name: "cnn_rnn"`) : encodeur convolutif à 5 étages (`224 -> 112 -> 56 -> 28 -> 14 -> 7`) suivi d'une normalisation `LayerNorm`, d'un réseau récurrent bidirectionnel (RNN, GRU ou LSTM) parcourant les 49 jetons spatiaux et d'une moyenne globale.
* **`src/models/beefy_cnn.py`** (`model.name: "convolutional_resnet"`) : architecture purement convolutive inspirée de ConvNeXt (stem `4x4`, convolutions séparables en profondeur `7x7`, `LayerNorm2d`, `GELU` et modulation résiduelle `LayerScale`).

### E. Entraînement et utilitaires : `src/training/` & `src/utils/`

* **`src/training/trainer.py`** (`MarineTrainer`) :
  * Gère AdamW avec exclusion du `weight_decay` sur les paramètres 1D, montée linéaire (*warmup*) puis décroissance en cosinus par batch.
  * Utilise automatiquement **AMP `bfloat16`** sur GPU compatibles (RTX 3090, RTX 5080) afin d'éviter tout débordement `float16` (`> 65 504`), avec repli automatique vers `float16` + `GradScaler` sur architectures plus anciennes.
  * Écrête les gradients (`clip_grad_norm_`) et affiche en direct dans la barre `tqdm` la perte (`loss`), la norme du gradient (`gn`) et le taux d'apprentissage (`lr`).
* **`src/training/metrics.py`** (`ClassificationMetricTracker`) : calcule l'exactitude Top-1 et le score Macro-F1 via `torch.bincount` avec réduction globale `all_reduce` en mode DDP.
* **`src/utils/device.py`** : sélectionne automatiquement `DDP (Cluster Linux) -> CUDA (NVIDIA RTX) -> MPS (Apple Silicon) -> CPU`.
* **`src/utils/checkpoint.py`** : sauvegarde atomiquement `<modele>_last.pt` et `<modele>_best.pt` via fichiers temporaires et `os.replace()`.
* **`src/utils/logger.py`** & **`src/utils/visualize.py`** : journalisent chaque epoch dans `logs/metrics.csv` et tracent les courbes dans `logs/training_curves.png`.

---

## 3. GUIDE OPÉRATIONNEL CLUSTER DCE (SLURM CHEATSHEET)

Sur le cluster DCE (`chome`), les partitions GPU principales sont **`gpu_inter`** (sessions interactives `--pty bash` pour tests rapides et inférence) et **`gpu_prod_long`** (jobs longs en arrière-plan via `sbatch` uniquement). L'option `--exclude=sh00,sh[10-22],tx[00-16]` cible les nœuds équipés de GPU à 16–24 Go de VRAM (RTX 5080 sur `dani*`, RTX 3090 sur `sh[01-09]`).

### 1. Inspecter les GPU disponibles et l'état de la file

```bash
# Voir l'état des partitions et des nœuds libres / alloués
sinfo -p gpu_inter,gpu_prod_long -o "%20P %10a %10l %6D %15t %25G %N"

# Surveiller ses jobs en cours ou en attente
squeue -u $USER
```

### 2. Demander un GPU interactif (`gpu_inter`) et lancer le `venv`

```bash
# 1. Allouer un nœud GPU interactif pour 1h avec 12 cœurs CPU
srun -p gpu_inter -t 01:00:00 --cpus-per-task=12 --exclude=sh00,sh[10-22],tx[00-16] --pty bash

# 2. Une fois sur le nœud de calcul (ex: dani05), créer le venv dans le NVMe local ($TMPDIR)
cd ~/marine-inaturalist
python3 -m venv $TMPDIR/venv
source $TMPDIR/venv/bin/activate
python -m pip install .

# (Optionnel) Vérifier le GPU alloué
nvidia-smi
```

### 3. Lancer une expérience en direct (dans une session `gpu_inter`)

```bash
# Entraînement rapide sur un sous-échantillon (ex. 10 epochs x 65k images ≈ 50 min)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m torchtmpl.main configs/cluster.yaml train --cluster --epochs 10 --max-samples 65000
```

### 4. Mettre une expérience longue en file d'attente (`sbatch` sur `gpu_prod_long`)

```bash
mkdir -p dce_outputs/slurm

cat << 'EOF' > dce_outputs/run_train.sbatch
#!/bin/bash
#SBATCH --job-name=marine-inaturalist
#SBATCH --partition=gpu_prod_long
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=12
#SBATCH --exclude=sh00,sh[10-22],tx[00-16]
#SBATCH --output=dce_outputs/slurm/train-%j.out
#SBATCH --error=dce_outputs/slurm/train-%j.err

cd ~/marine-inaturalist
python3 -m venv $TMPDIR/venv
source $TMPDIR/venv/bin/activate
python -m pip install .

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m torchtmpl.main configs/cluster.yaml train --cluster --epochs 10 --max-samples 200000
EOF

# Soumettre le job et suivre les logs en direct (continue même après déconnexion SSH)
sbatch dce_outputs/run_train.sbatch
tail -f dce_outputs/slurm/train-<JOBID>.out dce_outputs/slurm/train-<JOBID>.err
```

### 5. Reprendre depuis le dernier checkpoint (`--resume`)

Si un job est interrompu par limite de temps ou préemption, relancer simplement avec `--resume` (fonctionne aussi bien en `srun` qu'en modifiant la commande dans `run_train.sbatch`) :

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m torchtmpl.main configs/cluster.yaml train --cluster \
  --resume dce_outputs/checkpoints/convolutional_resnet_last.pt
```

### 6. Lancer une évaluation / générer `submission.csv`

Dans une session `gpu_inter` avec le `$TMPDIR/venv` activé :

```bash
# Générer les prédictions sur le jeu de test officiel du cluster
python -m torchtmpl.main configs/cluster.yaml test --cluster \
  --checkpoint dce_outputs/checkpoints/convolutional_resnet_best.pt \
  --test-dir /mounts/datasets/datasets/2026-iNaturalist/test \
  --output-csv dce_outputs/submissions/submission.csv

# Vérifier le fichier généré (en-tête, premières lignes, nombre de prédictions)
head -n 5 dce_outputs/submissions/submission.csv
wc -l dce_outputs/submissions/submission.csv
```

*(Depuis votre PC personnel, rapatrier ensuite le fichier via `scp sdim_12@dce.metz.centralesupelec.fr:~/marine-inaturalist/dce_outputs/submissions/submission.csv .`.)*

---

## 4. COMMANDES D'EXÉCUTION EN LOCAL (WINDOWS, MACOS, LINUX)

```bash
# 1. Inspecter train_keys.txt et tester l'accès S3
python -m scripts.00_inspecter_cles --data-root /chemin/vers/marine-inaturalist

# 2. Télécharger l'échantillon stratifié et créer train.csv / val.csv
python -m scripts.01_telecharger_et_couper --data-root /chemin/vers/marine-inaturalist

# 3. (Optionnel) Compacter les JPEG dans dataset.bin pour accélérer les I/O
python -m scripts.01b_pack_shard --data-root /chemin/vers/marine-inaturalist

# 4. Entraîner en mono-GPU (Windows RTX / Linux) ou Apple Silicon (macOS MPS)
python -m scripts.02_train --config configs/default.yaml --data-root /chemin/vers/marine-inaturalist

# 5. Reprendre un entraînement interrompu
python -m scripts.02_train --config configs/default.yaml --data-root /chemin/vers/marine-inaturalist --resume /chemin/vers/checkpoints/cnn_rnn_last.pt

# 6. Entraîner en distribué sur un cluster Linux multi-GPU (ex. 4 GPU NVIDIA RTX)
torchrun --nproc_per_node=4 -m scripts.02_train --config configs/beefy_cnn.yaml --data-root /scratch/marine-inaturalist

# 7. Évaluer sur validation ou générer une soumission test
python -m scripts.03_evaluate --mode val --data-root /chemin/vers/marine-inaturalist
python -m scripts.03_evaluate --mode test --data-root /chemin/vers/marine-inaturalist --test-dir /chemin/vers/test
```

---

## 5. TESTS ET INTÉGRATION CONTINUE (CI)

### Lancer les tests en local

```bash
pytest                       # tout (≈ 1 à 3 min sur CPU, dont 2 entraînements d'une epoch)
pytest -m "not slow"         # uniquement les tests rapides (sans entraînement de bout en bout)
ruff check .                 # lint (erreurs de syntaxe et pyflakes : noms indéfinis, imports inutilisés)
```

| Fichier de test | Ce qu'il vérifie |
| --- | --- |
| `tests/test_metrics.py` | Top-1 et Macro-F1 sur un cas calculé à la main, tracker vide, `reset()` |
| `tests/test_models.py` | Les deux architectures sont enregistrées, forme `(B, num_classes)` des sorties (RNN/GRU/LSTM), erreurs sur nom de modèle ou type de RNN inconnu |
| `tests/test_config.py` | Chaque YAML de `configs/` se charge et désigne un modèle existant ; `--data-root` et `MARINE_DATA_ROOT` relocalisent tous les chemins |
| `tests/test_dataset.py` | Forme des échantillons ; les lectures via `dataset.bin` donnent exactement les mêmes pixels que les lectures disque |
| `tests/test_smoke_train.py` | Une epoch complète sur CPU pour `default.yaml` et `beefy_cnn.yaml` : checkpoint `*_last.pt` et `metrics.csv` créés, pas de `crash.log` |

Le jeu de données factice (3 espèces, 18 images 64x48) est généré à la volée dans un dossier temporaire par `tests/conftest.py` : aucun téléchargement, aucune donnée réelle.

### Ce que la CI ne couvre pas

Les runners GitHub n'ont pas de GPU : la CI ne teste donc ni DDP/NCCL, ni l'AMP (`bfloat16`/`float16`), ni `channels_last`/`CudaPrefetcher` sur CUDA. Ces chemins se valident à la main sur le cluster.

### Activer la CI sur GitHub

1. Les fichiers sont déjà au bon endroit : `.github/workflows/ci.yml` à la **racine du dépôt** (le dossier `.github/workflows/` est obligatoire, GitHub ignore tout autre emplacement).
2. Faire un `git add .github tests pyproject.toml && git commit && git push` sur la branche `main` (ou ouvrir une Pull Request).
3. Ouvrir l'onglet **Actions** du dépôt : le workflow *CI* apparaît et s'exécute à chaque push sur `main` et à chaque Pull Request. Si GitHub affiche un bouton « I understand my workflows, go ahead and enable them » (fréquent sur un fork), le cliquer.
4. Lancement manuel : Actions → *CI* → **Run workflow**.
5. (Recommandé) Rendre la CI obligatoire : **Settings → Branches → Add branch protection rule** sur `main` → cocher *Require status checks to pass before merging* → sélectionner `Lint (ruff)` et `Tests (Python 3.10)` / `Tests (Python 3.12)` (ces noms n'apparaissent dans la liste qu'après une première exécution).
6. (Optionnel) Badge à coller en haut du README (remplacer `<utilisateur>/<depot>`) :
   `![CI](https://github.com/<utilisateur>/<depot>/actions/workflows/ci.yml/badge.svg)`

Le workflow installe PyTorch en version CPU (`--index-url https://download.pytorch.org/whl/cpu`) avant le projet, ce qui évite de télécharger plusieurs Go de bibliothèques CUDA inutiles.

---

## 6. DOCKER (OPTIONNEL, PREUVE DE CONCEPT)

Le projet peut être lancé dans un conteneur, mais ce n'est **pas** nécessaire : le workflow `.venv` + `pyproject.toml` reste la méthode de référence. Principes :

* l'image ne contient **que le code et les dépendances** ; données, checkpoints et logs vivent dans un volume monté sur `/data` (la variable `MARINE_DATA_ROOT=/data` relocalise tous les chemins, comme `--data-root`) ;
* les dépendances sont lues dans `pyproject.toml` (une seule liste à maintenir) ; `torch`/`torchvision` viennent de l'image de base `pytorch/pytorch`.

```bash
# Construire l'image (depuis la racine du dépôt)
docker build -t marine-baseline .

# Vérifier que ça démarre
docker run --rm marine-baseline

# Entraîner sur un GPU (nécessite le NVIDIA Container Toolkit)
docker run --rm --gpus all --ipc=host -v /chemin/vers/marine-inaturalist:/data \
  marine-baseline python -m scripts.02_train --config configs/default.yaml

# Plusieurs GPU sur une même machine
docker run --rm --gpus all --ipc=host -v /chemin/vers/marine-inaturalist:/data \
  marine-baseline torchrun --nproc_per_node=4 -m scripts.02_train --config configs/beefy_cnn.yaml

# Éviter des fichiers appartenant à root dans le volume (Linux)
docker run --rm --gpus all --ipc=host --user $(id -u):$(id -g) -v ... marine-baseline ...
```

`--ipc=host` (ou `--shm-size=8g`) est nécessaire dès que `num_workers > 0` : la mémoire partagée par défaut de Docker (64 Mo) fait planter les workers du `DataLoader`.

Une vérification optionnelle de la construction de l'image existe dans `.github/workflows/docker.yml` : elle se déclenche uniquement quand le `Dockerfile`, `.dockerignore` ou `pyproject.toml` change dans une Pull Request, ou à la demande (Actions → *Docker build* → **Run workflow**). Rien n'est publié sur un registre.

Remarque : la plupart des clusters HPC interdisent Docker. Si un jour l'image est utile là-bas, Apptainer peut la convertir (`apptainer pull marine.sif docker://...`), mais ce n'est pas couvert ici.