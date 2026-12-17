"""Tests of loss.py."""

import torch

from geometry import Pose, pixel_lattice, so3_exp
from loss import lever_arm, pose_loss, pose_metrics


def _truth(n: int = 8) -> Pose:
    """Random poses."""
    g = torch.Generator().manual_seed(0)
    return Pose(so3_exp(torch.randn(n, 3, generator=g)), torch.rand(n, 3, generator=g) * 50, torch.ones(n))


def test_lever_arm_is_the_rms_radius() -> None:
    """For 256 x 256 the RMS distance from the centre is sqrt(2 (256^2 - 1) / 12)."""
    assert abs(lever_arm(256, 256) - (2 * (256**2 - 1) / 12) ** 0.5) < 1e-3


def test_loss_is_zero_at_the_truth_and_sums_its_terms() -> None:
    """The loss is 0 at the truth, and a shift of one lever arm adds 1."""
    true, lever = _truth(), lever_arm(64, 64)
    loss, parts = pose_loss(true.R, true.t, true, lever)
    assert loss.item() < 1e-10
    shifted, _ = pose_loss(true.R, true.t + torch.tensor([lever, 0.0, 0.0]), true, lever)
    assert abs(shifted.item() - 1.0) < 1e-5


def test_metrics_read_known_errors() -> None:
    """A pure shift has no rotation error, and its centre and RMS errors are its length."""
    true = _truth()
    mets = pose_metrics(true.R, true.t + torch.tensor([3.0, 0.0, 4.0]), true, pixel_lattice(16, 16, "cpu"))
    assert mets["drot_deg"].max() < 0.1
    assert torch.allclose(mets["dt_vox"], torch.full((8,), 5.0)) and torch.allclose(mets["rms_vox"], torch.full((8,), 5.0))
