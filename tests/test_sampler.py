"""Tests of sampler.py."""

import torch

from geometry import pixel_lattice, voxel_to_normalised
from sampler import PLANES, SamplerConfig, draw_poses, euler_to_matrix, plane_coords, sample_slices, stretch_matrices


def test_draws_respect_the_ranges() -> None:
    """Centres stay inside the margins, scales inside their range, rotations proper."""
    cfg = SamplerConfig(scale_range=(0.5, 2.0), center_margin=(0.2, 0.0, 0.4))
    pose = draw_poses(cfg, (101, 51, 11), 2000, torch.Generator().manual_seed(0))
    assert torch.allclose(pose.R @ pose.R.transpose(1, 2), torch.eye(3).expand(2000, 3, 3), atol=1e-5)
    low, high = pose.t.min(0).values, pose.t.max(0).values
    assert (low >= torch.tensor([20.0, 0.0, 4.0]) - 1e-4).all() and (high <= torch.tensor([80.0, 50.0, 6.0]) + 1e-4).all()
    assert pose.s.min() >= 0.5 and pose.s.max() <= 2.0 and abs(pose.s.log().mean().item()) < 0.05


def test_zero_range_draws_the_centre_orientation() -> None:
    """With no angle range every pose has the centre orientation, and each plane's normal is its axis."""
    for axis, name in enumerate(("sagittal", "coronal", "axial")):
        cfg = SamplerConfig(angle_center=PLANES[name], angle_range=(0.0, 0.0, 0.0))
        pose = draw_poses(cfg, (10, 10, 10), 4)
        assert torch.allclose(pose.R, euler_to_matrix(torch.tensor([PLANES[name]], dtype=torch.float64)).float())
        assert torch.allclose(pose.R[:, :, 0].abs()[:, axis], torch.ones(4), atol=1e-6)


def test_plane_coords_are_the_pose_applied_to_the_lattice() -> None:
    """The readout grid is the pose's image of the slice lattice."""
    shape = (30, 40, 50)
    pose = draw_poses(SamplerConfig(), shape, 3, torch.Generator().manual_seed(1))
    expected = voxel_to_normalised(pose.apply(pixel_lattice(16, 16, "cpu")), shape)
    assert torch.allclose(plane_coords(shape, pose, 16), expected, atol=1e-5)


def test_stretch_keeps_area_and_bounds_the_ratio() -> None:
    """Each stretch has determinant 1 and an axis ratio at most 1 + max_ratio."""
    A = stretch_matrices(500, 0.5, torch.Generator().manual_seed(2))
    assert torch.allclose(torch.det(A), torch.ones(500), atol=1e-5)
    singular = torch.linalg.svdvals(A)
    assert (singular[:, 0] / singular[:, 1] <= 1.5 + 1e-4).all()


def test_sample_slices_reads_a_linear_volume_exactly() -> None:
    """On a volume linear in its coordinates, every slice pixel reads the value at its voxel."""
    shape = (20, 24, 28)
    d, h, w = torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in shape], indexing="ij")
    volume = d + 2 * h + 3 * w
    pose = draw_poses(SamplerConfig(center_margin=0.45, scale_range=(0.1, 0.1)), shape, 2)
    voxels = pose.apply(pixel_lattice(8, 8, "cpu"))
    expected = voxels[:, 0] + 2 * voxels[:, 1] + 3 * voxels[:, 2]
    assert torch.allclose(sample_slices(volume, pose, 8)[:, 0], expected, atol=1e-3)
