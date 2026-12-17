"""End to end on the CPU: train for one short epoch, place two rendered slices, score them against their poses."""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate  # noqa: E402
import predict  # noqa: E402
import train  # noqa: E402
from geometry import Pose, pixel_lattice, render_at_pose, so3_exp  # noqa: E402
from model import PoseRegressor  # noqa: E402
from slices import write_poses  # noqa: E402


def test_train_predict_evaluate(tmp_path, monkeypatch) -> None:
    """Each script runs and writes its files; a slice placed by its true pose scores near 0."""
    index = np.arange(48) - 23.5
    ball = (index[:, None, None] ** 2 + index[None, :, None] ** 2 + index[None, None, :] ** 2) <= 20.0**2
    data = (np.random.default_rng(0).random((48, 48, 48)) * ball + ball).astype(np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "volume.nii.gz")
    run = tmp_path / "run"
    monkeypatch.setattr(train, "STEPS_PER_EPOCH", 2)
    monkeypatch.setattr(train, "VAL_BATCHES", 1)
    monkeypatch.setattr(train, "PoseRegressor", lambda channels, pretrained: PoseRegressor(channels, pretrained=False))
    monkeypatch.setattr(sys, "argv", ["train.py", "--volume", str(tmp_path / "volume.nii.gz"), "--out", str(run),
                                      "--features", "raw", "--epochs", "1", "--batch-size", "2"])
    train.main()
    for name in ("model.pt", "volume.nii.gz", "mask.nii.gz", "check.png", "train.log"):
        assert (run / name).exists()

    prepared = nib.load(run / "volume.nii.gz")
    volume = torch.from_numpy(prepared.get_fdata(dtype="float32"))
    names, matrices = [], []
    for n, omega in enumerate(([0.2, 0.1, -0.3], [1.0, -0.4, 0.2])):
        R, t = so3_exp(torch.tensor([omega])), torch.tensor([[23.0, 24.0, 22.0]])
        image = render_at_pose(volume, Pose(R, t, torch.ones(1)), pixel_lattice(60, 60, "cpu"))[0, 0].numpy()
        Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(tmp_path / f"s{n}.png")
        R, t = R[0].double().numpy(), t[0].double().numpy()
        voxel = np.eye(4)
        voxel[:3, :3] = np.stack([R[:, 2], R[:, 1], R[:, 0]], 1)
        voxel[:3, 3] = t - 29.5 * (R[:, 1] + R[:, 2])
        names.append(f"s{n}")
        matrices.append(prepared.affine @ voxel)
    write_poses(tmp_path / "reference.csv", names, [(60, 60)] * 2, matrices)

    monkeypatch.setattr(sys, "argv", ["predict.py", "--run", str(run), "--pixel-size", "1", "--no-refine",
                                      str(tmp_path / "s0.png"), str(tmp_path / "s1.png")])
    predict.main()
    for name in ("poses.csv", "s0.nii.gz", "s0.png", "s1.png"):
        assert (run / "predictions" / name).exists()
    monkeypatch.setattr(sys, "argv", ["evaluate.py", str(run / "predictions" / "poses.csv"), str(tmp_path / "reference.csv")])
    evaluate.main()
    assert (run / "predictions" / "errors.csv").exists()
    monkeypatch.setattr(sys, "argv", ["evaluate.py", str(tmp_path / "reference.csv"), str(tmp_path / "reference.csv")])
    evaluate.main()
    rows = (tmp_path / "errors.csv").read_text().splitlines()[1:]
    assert all(float(row.split(",")[1]) < 1e-3 and float(row.split(",")[2]) < 1e-6 for row in rows)
