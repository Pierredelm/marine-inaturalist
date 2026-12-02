#!/usr/bin/python

import os
import sys
import subprocess
import tempfile


def makejob(commit_id, configpath, nruns):
    return f"""#!/bin/bash

#SBATCH --job-name=marine-inaturalist
#SBATCH --nodes=1
#SBATCH --partition=gpu_prod_long
#SBATCH --time=16:00:00
#SBATCH --exclude=sh00,sh[10-19]
#SBATCH --cpus-per-task=12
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
if [ -f "${{current_dir}}/venv/bin/activate" ]; then
    source "${{current_dir}}/venv/bin/activate"
else
    python3 -m venv --system-site-packages venv
    source venv/bin/activate
    # Install the library without reinstalling heavy system/CUDA packages
    python -m pip install --no-deps --no-build-isolation .
fi

ln -s "${{current_dir}}/dce_outputs" "$TMPDIR/code/dce_outputs"

echo "Training"
python -m torchtmpl.main {configpath} train --cluster

if [[ $? != 0 ]]; then
    exit -1
fi
"""


def submit_job(job):
    os.makedirs("dce_outputs/slurm", exist_ok=True)
    sbatch_path = os.path.join("dce_outputs", "job.sbatch")
    with open(sbatch_path, "w") as fp:
        fp.write(job)
    os.system(f"sbatch {sbatch_path}")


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

if len(sys.argv) not in [2, 3]:
    print(f"Usage : {sys.argv[0]} config.yaml <nruns|1>")
    sys.exit(-1)

configpath = sys.argv[1]
if len(sys.argv) == 2:
    nruns = 1
else:
    nruns = int(sys.argv[2])

# Copy the config inside dce_outputs/ with absolute paths so everything stays in one folder
os.makedirs("dce_outputs/configs", exist_ok=True)
tmp_configfilepath = os.path.abspath(
    tempfile.mkstemp(dir="./dce_outputs/configs", suffix="-config.yml")[1]
)
os.system(f"cp {configpath} {tmp_configfilepath}")

# Launch the batch jobs
submit_job(makejob(commit_id, tmp_configfilepath, nruns))