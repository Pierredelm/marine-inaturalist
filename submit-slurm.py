#!/usr/bin/python

import argparse
import os
import subprocess
import tempfile


def makejob(commit_id, configpath, nruns, partition, walltime, extra_args, mode="train"):
    return f"""#!/bin/bash

#SBATCH --job-name=marine-inaturalist
#SBATCH --nodes=1
#SBATCH --partition={partition}
#SBATCH --time={walltime}
# 1080Ti (sh10-16) et 3080 10 Go (sh00, sh17-19) exclus : on garde les 3090 24 Go
#SBATCH --exclude=sh00,sh[10-19]
#SBATCH --cpus-per-task=8
#SBATCH --output=dce_outputs/slurm/slurm-%A_%a.out
#SBATCH --error=dce_outputs/slurm/slurm-%A_%a.err
#SBATCH --array=1-{nruns}

current_dir=`pwd`
export PATH=$PATH:~/.local/bin
export MPLBACKEND=Agg
export NO_ALBUMENTATIONS_UPDATE=1

echo "Session " ${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}

echo "Running on " $(hostname)

echo "Copying the source directory and data"
date
mkdir $TMPDIR/code
rsync -r --exclude logs --exclude logslurms --exclude dce_outputs --exclude configs --exclude venv . $TMPDIR/code

echo "Checking out the correct version of the code commit_id {commit_id}"
cd $TMPDIR/code
git checkout {commit_id}


echo "Setting up the virtual environment"
python3 -m venv venv
source venv/bin/activate

# Install the library
python -m pip install .

ln -s "${{current_dir}}/dce_outputs" "$TMPDIR/code/dce_outputs"

echo "Training"
python -m torchtmpl.main {configpath} {mode} --cluster {extra_args}

if [[ $? != 0 ]]; then
    exit -1
fi
"""


def submit_job(job, dependency=None):
    os.makedirs("dce_outputs/slurm", exist_ok=True)
    sbatch_path = os.path.join("dce_outputs", "job.sbatch")
    with open(sbatch_path, "w") as fp:
        fp.write(job)
    cmd = ["sbatch", "--parsable"] + ([f"--dependency={dependency}"] if dependency else []) + [sbatch_path]
    job_id = subprocess.check_output(cmd).decode().strip().split(";")[0]
    print(f"Job soumis : {job_id}")
    return job_id


# Ensure all the modified files have been staged and commited
# This is to guarantee that the commit id is a reliable certificate
# of the version of the code you want to evaluate
result = int(
    subprocess.run(
        "expr $(git diff --name-only | wc -l) + $(git diff --name-only --cached | wc -l)",
        shell=True,
        stdout=subprocess.PIPE,
    ).stdout.decode()
)
if result > 0:
    print(f"We found {result} modifications either not staged or not commited")
    raise RuntimeError(
        "You must stage and commit every modification before submission "
    )

commit_id = subprocess.check_output(
    "git log --pretty=format:'%H' -n 1", shell=True
).decode()

print(f"I will be using the commit id {commit_id}")

# Ensure the single DCE output directory exists
os.makedirs("dce_outputs/slurm", exist_ok=True)

parser = argparse.ArgumentParser(description="Soumet un entraînement sur le DCE")
parser.add_argument("config")
parser.add_argument("nruns", nargs="?", type=int, default=1)
parser.add_argument("--partition", default="gpu_prod_long")
parser.add_argument("--time", default="47:50:00", help="durée max du job (2 jours max sur gpu_prod_long)")
parser.add_argument("--mode", choices=["train", "test"], default="train",
                    help="test : config est alors un dossier de run, on génère le CSV Kaggle")
parser.add_argument("--dependency", default=None, help="ex: afterany:225512 pour enchaîner après un job")
args, extra = parser.parse_known_args()
# tout ce qui n'est pas reconnu ici est passé à torchtmpl.main (ex: --max-samples 50000 --epochs 1)
extra_args = " ".join(a for a in extra if a != "--")
configpath = args.config
nruns = args.nruns

if args.mode == "train":
    # Copie de la config dans dce_outputs/ pour que le job garde la version soumise
    os.makedirs("dce_outputs/configs", exist_ok=True)
    configpath = os.path.abspath(tempfile.mkstemp(dir="./dce_outputs/configs", suffix="-config.yml")[1])
    os.system(f"cp {args.config} {configpath}")
else:
    configpath = os.path.abspath(configpath)

submit_job(
    makejob(commit_id, configpath, nruns, args.partition, args.time, extra_args, args.mode),
    dependency=args.dependency,
)
