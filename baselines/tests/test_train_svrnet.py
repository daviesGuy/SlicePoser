"""Tests of train_svrnet.py, on the CPU, a few steps each."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

import train_svrnet
from test_svrnet import _volume

KNOBS = {"BATCH_SIZE": 2, "SAVE_STEPS": 2, "VAL_STEPS": 2, "VAL_BATCHES": 1, "LOG_STEPS": 1}


def _write_run(folder: Path) -> Path:
    """A run folder as scripts/train.py leaves it: the volume, its mask and a model.pt with the sampler."""
    run = folder / "run"
    run.mkdir()
    volume = _volume().numpy()
    nib.save(nib.Nifti1Image(volume, np.eye(4)), run / "volume.nii.gz")
    nib.save(nib.Nifti1Image((volume > 0).astype(np.float32), np.eye(4)), run / "mask.nii.gz")
    sampler = {"angle_center": [0.0] * 3, "angle_range": [180.0] * 3, "scale_range": [0.5, 2.0],
               "center_margin": [0.2] * 3}
    torch.save({"state_dict": {}, "config": {"features": "raw", "sampler": sampler}}, run / "model.pt")
    return run


def _train(monkeypatch, run: Path, name: str, iterations: int, *extra: str) -> dict:
    """Run train_svrnet.main on the CPU with the small knobs; return its model.pt."""
    for key, value in KNOBS.items():
        monkeypatch.setattr(train_svrnet, key, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    train_svrnet.main(["--run", str(run), "--fov", "256", "--iterations", str(iterations),
                       "--out", str(run / name), *extra])
    return torch.load(run / name / "model.pt", weights_only=False)


def test_resume_continues_the_same_run(tmp_path, monkeypatch) -> None:
    """2 steps then a resume to 4 give the weights of 4 straight steps: the draws and dropout continue."""
    run = _write_run(tmp_path)
    straight = _train(monkeypatch, run, "straight", 4)
    _train(monkeypatch, run, "split", 2)
    split = _train(monkeypatch, run, "split", 4, "--resume")
    assert straight["step"] == split["step"] == 4 and straight["scale"] == 1.0 and straight["augment"] == []
    for key, value in straight["state_dict"].items():
        assert torch.equal(value, split["state_dict"][key]), key


def test_log_holds_the_loss_and_the_scores(tmp_path, monkeypatch) -> None:
    """Each step logs the loss, and each scoring the errors on clean slices."""
    run = _write_run(tmp_path)
    _train(monkeypatch, run, "log", 2)
    rows = [json.loads(line) for line in (run / "log" / "log.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows if "loss" in row] == [1, 2]
    val = [row["val"] for row in rows if "val" in row]
    assert len(val) == 1 and np.isfinite(val[0]["drot_deg"])


@pytest.mark.parametrize("augment", ["intensity,geometric,destructive"])
def test_augmented_training_records_its_groups(tmp_path, monkeypatch, augment: str) -> None:
    """Training with train.py's augmentation reads the run's mask and records the groups."""
    run = _write_run(tmp_path)
    assert _train(monkeypatch, run, "aug", 2, "--augment", augment)["augment"] == augment.split(",")
