"""Tests of geometry.py."""

import math

import torch

from geometry import (Pose, normalised_to_voxel, pixel_lattice, pose_error, pose_rms, quat_to_matrix, render_at_pose,
                      sample_at_coords, so3_exp, svd_project, voxel_to_normalised)


def test_pose_puts_the_lattice_on_its_plane() -> None:
    """Pixel (i, j) lands at t + s ((i - c) row + (j - c) column), the normal untouched."""
    R = so3_exp(torch.tensor([[0.3, -0.5, 0.2]]))
    pose = Pose(R, torch.tensor([[10.0, 20.0, 30.0]]), torch.tensor([2.0]))
    points = pose.apply(pixel_lattice(5, 7, "cpu"))
    expected = pose.t[0] + 2.0 * ((1 - 2.0) * R[0, :, 1] + (6 - 3.0) * R[0, :, 2])
    assert torch.allclose(points[0, :, 1, 6], expected, atol=1e-5)
    assert torch.allclose(points[0, :, 2, 3], pose.t[0])


def test_normalised_and_voxel_frames_round_trip() -> None:
    """-1 and 1 are the first and last voxel; the two maps invert each other."""
    shape = (10, 20, 30)
    ends = torch.tensor([-1.0, 1.0]).view(1, 1, 2, 1).expand(1, 3, 2, 1)
    voxels = normalised_to_voxel(ends, shape)
    assert torch.allclose(voxels[0, :, 1, 0], torch.tensor([9.0, 19.0, 29.0]))
    coords = torch.rand(2, 3, 4, 5) * 2 - 1
    assert torch.allclose(voxel_to_normalised(normalised_to_voxel(coords, shape), shape), coords, atol=1e-6)


def test_render_reads_the_volume_and_carries_gradient() -> None:
    """An axis-aligned pose reads a plane of the volume, and the render is differentiable in the pose."""
    volume = torch.rand(8, 9, 10)
    pose = Pose(torch.eye(3)[None], torch.tensor([[3.0, 4.0, 4.5]]), torch.ones(1))
    out = render_at_pose(volume, pose, pixel_lattice(9, 10, "cpu"))
    assert torch.allclose(out[0, 0], volume[3], atol=1e-6)
    t = pose.t.clone().requires_grad_(True)
    render_at_pose(volume, Pose(pose.R, t + 0.3, pose.s), pixel_lattice(9, 10, "cpu")).sum().backward()
    assert t.grad.abs().sum() > 0


def test_sample_at_coords_reads_zero_outside() -> None:
    """Coordinates beyond the frame read 0."""
    coords = torch.full((1, 3, 2, 2), 1.5)
    assert sample_at_coords(torch.ones(4, 4, 4), coords).abs().max() == 0


def test_pose_error_and_rms() -> None:
    """A 90-degree turn reads 90 degrees; a pure shift reads its length in both measures."""
    a = Pose(torch.eye(3)[None], torch.zeros(1, 3), torch.ones(1))
    turned = Pose(so3_exp(torch.tensor([[math.pi / 2, 0.0, 0.0]])), torch.zeros(1, 3), torch.ones(1))
    shifted = Pose(a.R, torch.tensor([[3.0, 4.0, 0.0]]), a.s)
    assert abs(pose_error(turned, a)[0].item() - 90.0) < 1e-3
    assert abs(pose_error(shifted, a)[1].item() - 5.0) < 1e-6
    assert abs(pose_rms(shifted, a, pixel_lattice(8, 8, "cpu")).item() - 5.0) < 1e-5


def test_svd_project_gives_the_nearest_rotation() -> None:
    """Rotations stay put; any matrix maps to a proper rotation no farther than random rotations."""
    R = so3_exp(torch.randn(16, 3))
    assert torch.allclose(svd_project(R), R, atol=1e-5)
    m = torch.randn(16, 3, 3)
    P = svd_project(m)
    assert torch.allclose(P @ P.transpose(1, 2), torch.eye(3).expand(16, 3, 3), atol=1e-5)
    assert torch.allclose(torch.det(P), torch.ones(16), atol=1e-5)
    assert ((m - P).flatten(1).norm(dim=1) <= (m - R).flatten(1).norm(dim=1) + 1e-5).all()


def test_rotation_charts_agree() -> None:
    """A quaternion and the axis-angle vector of the same turn give the same matrix, at any quaternion length."""
    axis, angle = torch.tensor([0.6, 0.0, 0.8]), 0.7
    q = torch.cat([torch.tensor([math.cos(angle / 2)]), math.sin(angle / 2) * axis])[None]
    assert torch.allclose(quat_to_matrix(q), so3_exp(angle * axis[None]), atol=1e-6)
    assert torch.allclose(quat_to_matrix(3 * q), quat_to_matrix(q), atol=1e-6)
    assert torch.allclose(so3_exp(torch.zeros(1, 3)), torch.eye(3)[None])
