"""Tests of refine.py, on a synthetic volume."""

import torch

from geometry import Pose, pixel_lattice, pose_error, render_at_pose, so3_exp
from refine import (PRIOR_WEIGHT, STARTS, TURN_COST, TURNS, mutual_information, normalised_gradient_fields, prior,
                    refine, start_poses)


def _volume(n: int = 64) -> torch.Tensor:
    """A smooth random volume in [0, 1]."""
    g = torch.Generator().manual_seed(0)
    v = torch.nn.functional.interpolate(torch.rand(1, 1, 8, 8, 8, generator=g), size=(n, n, n), mode="trilinear")[0, 0]
    return (v - v.min()) / (v.max() - v.min())


def test_mi_and_ngf_peak_on_a_match() -> None:
    """An image scores higher against itself than against an unrelated image."""
    g = torch.Generator().manual_seed(1)
    a = torch.nn.functional.avg_pool2d(torch.rand(2, 1, 66, 66, generator=g), 3, stride=1)
    b = torch.nn.functional.avg_pool2d(torch.rand(2, 1, 66, 66, generator=g), 3, stride=1)
    assert (mutual_information(a, a) > mutual_information(a, b) + 0.5).all()
    assert (normalised_gradient_fields(a, a) > normalised_gradient_fields(a, b) + 0.3).all()


def test_prior_is_zero_at_the_prediction_and_charges_a_turn() -> None:
    """The prior is 0 at the prediction and exactly the turn cost at each 180-degree turn of it."""
    R0 = so3_exp(torch.tensor([[0.3, -0.2, 0.5]]))
    t0 = torch.tensor([[10.0, 20.0, 30.0]])
    assert prior(R0, t0, R0, t0, 5.0).abs().max() < 1e-4
    for signs in TURNS:
        turned = R0 @ torch.diag(torch.tensor(signs))
        assert torch.allclose(prior(turned, t0, R0, t0, 5.0), torch.tensor([TURN_COST / PRIOR_WEIGHT]), atol=1e-3)


def test_start_poses_keep_the_prediction_first() -> None:
    """Each slice gets 4 x STARTS starts, the first of them the prediction itself."""
    pose = Pose(so3_exp(torch.randn(2, 3)), torch.rand(2, 3) * 20, torch.ones(2))
    starts = start_poses(pose, [0, 1], 5.0)
    assert starts.R.shape == (2 * 4 * STARTS, 3, 3)
    first = slice(0, None, 4 * STARTS)
    assert torch.allclose(starts.R[first], pose.R) and torch.equal(starts.t[first], pose.t)
    again = start_poses(pose, [0, 1], 5.0)
    assert torch.equal(starts.R, again.R) and torch.equal(starts.t, again.t)


def test_refine_recovers_a_perturbed_pose() -> None:
    """From 8 degrees and 3 voxels off, the refinement returns close to the true pose."""
    volume = _volume()
    truth = Pose(so3_exp(torch.tensor([[0.4, -0.3, 0.2]])), torch.tensor([[31.5, 31.5, 31.5]]), torch.tensor([0.5]))
    patch = render_at_pose(volume, truth, pixel_lattice(64, 64, torch.device("cpu")))
    nudge = so3_exp(torch.deg2rad(torch.tensor([[8.0, 0.0, 0.0]])))
    start = Pose(nudge @ truth.R, truth.t + torch.tensor([[3.0, 0.0, 0.0]]), truth.s)
    out = refine(volume, patch, start)
    rot0, dt0 = pose_error(start, truth)
    rot, dt = pose_error(out, truth)
    assert torch.equal(out.s, start.s)
    assert rot.item() < rot0.item() / 2 and dt.item() < dt0.item() / 2, (rot, dt)
