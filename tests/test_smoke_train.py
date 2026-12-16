"""Test de bout en bout : 1 epoch sur CPU avec le mini-jeu de données, pour chaque configuration fournie."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.conftest import REPO_ROOT


@pytest.mark.slow
@pytest.mark.parametrize(
    ("config_name", "checkpoint_prefix"),
    [("default.yaml", "cnn_rnn"), ("beefy_cnn.yaml", "convolutional_resnet")],
)
def test_one_epoch_runs_and_writes_outputs(fake_dataset: Path, config_name: str, checkpoint_prefix: str) -> None:
    command = [
        sys.executable,
        "-m",
        "torchtmpl.main",
        str(REPO_ROOT / "configs" / config_name),
        "train",
        "--data-root",
        str(fake_dataset),
        "--epochs",
        "1",
        "--batch-size",
        "4",  # 12 images train + drop_last=True -> 3 lots (un batch_size trop grand donnerait 0 lot)
        "--num-workers",
        "0",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}  # force le CPU, même sur une machine avec GPU
    result = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900)

    assert result.returncode == 0, f"STDOUT:\n{result.stdout[-3000:]}\nSTDERR:\n{result.stderr[-3000:]}"
    run_dir = fake_dataset / "logs" / f"{checkpoint_prefix}_0"  # un dossier unique par run (comme le template)
    assert (run_dir / f"{checkpoint_prefix}_last.pt").exists()
    assert (run_dir / "config.yaml").exists()
    assert "Commit" in (run_dir / "summary.txt").read_text(encoding="utf-8")

    metrics_lines = (run_dir / "metrics.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) == 2  # en-tête + 1 epoch
    assert not (run_dir / "crash.log").exists()


@pytest.mark.slow
def test_train_then_test_writes_kaggle_csv(fake_dataset: Path) -> None:
    """Chaîne complète : train (1 epoch) puis test sur un dossier de run -> CSV `id,label` valide."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    cfg = str(REPO_ROOT / "configs" / "default.yaml")
    common = ["--data-root", str(fake_dataset)]
    train = [sys.executable, "-m", "torchtmpl.main", cfg, "train", *common,
             "--epochs", "1", "--batch-size", "4", "--num-workers", "0"]
    r = subprocess.run(train, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]

    run_dir = fake_dataset / "logs" / "cnn_rnn_0"
    out_csv = run_dir / "submission.csv"
    test = [sys.executable, "-m", "torchtmpl.main", str(run_dir), "test", *common,
            "--checkpoint", str(run_dir / "cnn_rnn_best.pt"),
            "--test-dir", str(fake_dataset / "images" / sorted(p.name for p in (fake_dataset / "images").iterdir())[0]),
            "--output-csv", str(out_csv)]
    r = subprocess.run(test, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "id,label"
    assert len(lines) == 1 + 6


@pytest.mark.slow
def test_run_dir_resumes_previous_job(fake_dataset: Path) -> None:
    """Deux jobs avec le même --run-dir : le second reprend le _last.pt du premier (jobs Slurm enchaînés)."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    run_dir = fake_dataset / "logs" / "chain"
    base = [sys.executable, "-m", "torchtmpl.main", str(REPO_ROOT / "configs" / "default.yaml"), "train",
            "--data-root", str(fake_dataset), "--batch-size", "4", "--num-workers", "0", "--run-dir", str(run_dir)]
    for epochs in ("1", "2"):
        r = subprocess.run([*base, "--epochs", epochs], cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                           timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
    assert "Reprise depuis" in r.stdout
    lines = (run_dir / "metrics.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3  # en-tête + epoch 1 (job 1) + epoch 2 (job 2)
