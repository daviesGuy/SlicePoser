"""Tests of run_svrnet.py, on the CPU."""

import nibabel as nib
import numpy as np
import torch
from PIL import Image

import run_svrnet
from geometry import pixel_lattice, render_at_pose
from sampler import SamplerConfig, draw_poses
from slices import read_poses
from test_train_svrnet import _train, _write_run


def test_runner_writes_a_pose_per_image(tmp_path, monkeypatch) -> None:
    """Images rendered from the volume are placed and written to poses.csv with proper rotations."""
    run = _write_run(tmp_path)
    _train(monkeypatch, run, "svrnet", 2)
    volume = torch.from_numpy(np.asarray(nib.load(run / "volume.nii.gz").dataobj, np.float32))
    pose = draw_poses(SamplerConfig(center_margin=0.4, scale_range=(0.3, 0.3)), tuple(volume.shape), 2)
    paths = []
    for n, image in enumerate(render_at_pose(volume / volume.max(), pose, pixel_lattice(80, 80, "cpu"))[:, 0]):
        paths.append(str(tmp_path / f"s{n}.png"))
        Image.fromarray((image.numpy() * 255).astype(np.uint8)).save(paths[-1])
    run_svrnet.main(["--run", str(run), "--pixel-size", "0.3", *paths])
    poses = read_poses(run / "svrnet" / "poses.csv")
    assert sorted(poses) == ["s0", "s1"]
    for matrix, shape in poses.values():
        R = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
        assert shape == (80, 80) and np.allclose(R.T @ R, np.eye(3), atol=1e-4)
