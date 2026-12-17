"""Random slice poses through a volume, and the slices they cut."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from geometry import Pose, device_constant

SIZE = 256   # side of a slice in pixels, as the network sees it

# Euler angles (degrees) of the three anatomical planes of a volume in RAS order, displayed
# superior up (anterior up for axial).
PLANES: dict[str, tuple[float, float, float]] = {
    "sagittal": (-90.0, 0.0, 0.0),
    "coronal": (-90.0, 0.0, -90.0),
    "axial": (180.0, 90.0, 0.0),
}


@dataclass
class SamplerConfig:
    """Where simulated slices are drawn.

    Args:
        angle_center: Euler angles in degrees about the volume's axes 0, 1 and 2; ``(0, 0, 0)``
            puts the normal along axis 0. `PLANES` holds the anatomical planes.
        angle_range: half-width in degrees of the uniform draw about ``angle_center`` on each
            angle; 180 on all three covers every orientation. The first angle turns the slice
            in its own plane, the other two tilt it.
        scale_range: voxels per slice pixel, drawn log-uniformly.
        center_margin: fraction of each axis kept clear of the border; the slice centre is
            drawn uniformly in the rest. One number, or one per axis.
    """

    angle_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angle_range: tuple[float, float, float] = (180.0, 180.0, 180.0)
    scale_range: tuple[float, float] = (0.5, 2.0)
    center_margin: float | tuple[float, float, float] = 0.2

    def margins(self) -> tuple[float, float, float]:
        """The centre margin of each axis."""
        m = self.center_margin
        margins = (float(m),) * 3 if isinstance(m, (int, float)) else tuple(float(v) for v in m)
        if len(margins) != 3 or any(not 0.0 <= v < 0.5 for v in margins):
            raise ValueError(f"center_margin needs 1 or 3 values in [0, 0.5), got {m!r}")
        return margins


def euler_to_matrix(angles: torch.Tensor) -> torch.Tensor:
    """Rotations ``(n, 3, 3)`` from Euler angles ``(n, 3)`` in degrees, ``R = R_2 R_1 R_0`` about the fixed axes."""
    c, s = torch.cos(torch.deg2rad(angles)), torch.sin(torch.deg2rad(angles))
    n = angles.shape[0]
    R = torch.eye(3, dtype=angles.dtype).repeat(n, 1, 1)
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        turn = torch.eye(3, dtype=angles.dtype).repeat(n, 1, 1)
        turn[:, a, a], turn[:, a, b], turn[:, b, a], turn[:, b, b] = c[:, axis], -s[:, axis], s[:, axis], c[:, axis]
        R = turn @ R
    return R


def draw_poses(cfg: SamplerConfig, shape: tuple[int, int, int], n: int,
               generator: torch.Generator | None = None) -> Pose:
    """Draw ``n`` slice poses in a ``(D, H, W)`` volume, on the CPU.

    Args:
        cfg: the ranges.
        shape: volume shape.
        n: number of poses.
        generator: CPU generator.

    Returns:
        The poses, float32.
    """
    center = torch.tensor(cfg.angle_center, dtype=torch.float64)
    spread = torch.tensor(cfg.angle_range, dtype=torch.float64)
    angles = center + spread * (2 * torch.rand(n, 3, generator=generator, dtype=torch.float64) - 1)
    lo, hi = math.log(cfg.scale_range[0]), math.log(cfg.scale_range[1])
    scale = torch.exp(lo + (hi - lo) * torch.rand(n, generator=generator, dtype=torch.float64))
    extent = torch.tensor(shape, dtype=torch.float64) - 1
    margin = torch.tensor(cfg.margins(), dtype=torch.float64)
    centre = extent * (margin + (1 - 2 * margin) * torch.rand(n, 3, generator=generator, dtype=torch.float64))
    return Pose(euler_to_matrix(angles).float(), centre.float(), scale.float())


def stretch_matrices(n: int, max_ratio: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """``(n, 2, 2)`` in-plane stretches of determinant 1: axis ratio log-uniform in ``[1, 1 + max_ratio]``, random axis."""
    theta = torch.rand(n, generator=generator) * math.pi
    a = torch.exp(torch.rand(n, generator=generator) * math.log1p(max_ratio) / 2)
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    return rot @ torch.diag_embed(torch.stack([a, 1.0 / a], -1)) @ rot.transpose(1, 2)


def plane_coords(shape: tuple[int, int, int], pose: Pose, size: int,
                 stretch: torch.Tensor | None = None) -> torch.Tensor:
    """The ``[-1, 1]`` coordinates ``(n, 3, size, size)`` of each pixel of slices at ``pose``.

    Args:
        shape: volume shape ``(D, H, W)``.
        pose: ``n`` poses.
        size: slice side in pixels.
        stretch: optional ``(n, 2, 2)`` in-plane matrices applied to the lattice before the pose.

    Returns:
        The coordinates, float32.
    """
    R, t, s = pose.R, pose.t, pose.s
    n = R.shape[0]
    axis = torch.arange(size, device=R.device, dtype=torch.float32) - (size - 1) / 2
    gh, gw = torch.meshgrid(axis, axis, indexing="ij")
    gh = (s.view(n, 1, 1) * gh).unsqueeze(-1)
    gw = (s.view(n, 1, 1) * gw).unsqueeze(-1)
    if stretch is not None:
        A = stretch.view(n, 2, 2, 1, 1, 1)
        gh, gw = A[:, 0, 0] * gh + A[:, 0, 1] * gw, A[:, 1, 0] * gh + A[:, 1, 1] * gw
    # Elementwise rather than a batched matmul, so a batch reads the same values as its slices one by one.
    coords = gh * R[:, None, None, :, 1] + gw * R[:, None, None, :, 2] + t.view(n, 1, 1, 3)
    coords = 2 * coords / (device_constant(tuple(shape), R.device, torch.float32) - 1) - 1
    return coords.permute(0, 3, 1, 2).contiguous()


def read_planes(volume: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Read a ``(D, H, W)`` volume bilinearly at ``(n, 3, h, w)`` coordinates: ``(n, 1, h, w)``, 0 outside."""
    D, H, W = volume.shape
    n, _, h, w = coords.shape
    grid = coords.permute(0, 2, 3, 1).flip(-1).view(1, n, h, w, 3)   # the slices ride on the depth axis
    return F.grid_sample(volume.view(1, 1, D, H, W), grid, mode="bilinear", padding_mode="zeros",
                         align_corners=True).view(n, 1, h, w)


def sample_slices(volume: torch.Tensor, pose: Pose, size: int = SIZE) -> torch.Tensor:
    """The ``(n, 1, size, size)`` slices of a ``(D, H, W)`` volume at ``pose``."""
    return read_planes(volume, plane_coords(tuple(volume.shape), pose, size))
