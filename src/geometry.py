"""Slice poses and the frames they live in.

A `Pose` maps the pixel lattice of a slice into the voxels of the volume, ``y = s R x + t``:
the columns of ``R`` are the slice normal, its row direction and its column direction, ``t`` is
the slice centre and ``s`` the voxels per slice pixel.
"""

import functools
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@functools.lru_cache(maxsize=None)
def device_constant(values: tuple, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    """A small constant tensor, made once per device and reused; do not write to it."""
    return torch.tensor(values, device=device, dtype=dtype)


@dataclass
class Pose:
    """A batch of similarity transforms ``y = s R x + t`` from slice pixels to voxels.

    Args:
        R: ``(B, 3, 3)`` rotations, columns (normal, row, column).
        t: ``(B, 3)`` slice centres in voxels.
        s: ``(B,)`` voxels per slice pixel.
    """

    R: torch.Tensor
    t: torch.Tensor
    s: torch.Tensor

    def apply(self, points: torch.Tensor) -> torch.Tensor:
        """Map ``(B or 1, 3, H, W)`` points to ``(B, 3, H, W)`` voxels."""
        H, W = points.shape[-2:]
        flat = points.reshape(points.shape[0], 3, H * W)
        out = self.s.view(-1, 1, 1) * (self.R @ flat) + self.t.view(-1, 3, 1)
        return out.reshape(out.shape[0], 3, H, W)

    def to(self, device: torch.device | str) -> "Pose":
        """The same poses on ``device``."""
        return Pose(self.R.to(device), self.t.to(device), self.s.to(device))


def normalised_to_voxel(coords: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """Convert ``(B, 3, H, W)`` coordinates in the ``[-1, 1]`` frame of a ``(D, H, W)`` volume to voxels."""
    half = device_constant(tuple((n - 1) / 2 for n in shape), coords.device, coords.dtype).view(1, 3, 1, 1)
    return (coords + 1) * half


def voxel_to_normalised(coords: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """Convert ``(B, 3, H, W)`` voxel coordinates of a ``(D, H, W)`` volume to the ``[-1, 1]`` frame."""
    half = device_constant(tuple((n - 1) / 2 for n in shape), coords.device, coords.dtype).view(1, 3, 1, 1)
    return coords / half - 1


def pixel_lattice(h: int, w: int, device: torch.device | str) -> torch.Tensor:
    """The ``(1, 3, h, w)`` slice lattice: pixel ``(i, j)`` at ``(0, i - (h - 1) / 2, j - (w - 1) / 2)``."""
    rows = torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2
    cols = torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2
    gi, gj = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack([torch.zeros_like(gi), gi, gj], dim=0).unsqueeze(0)


def sample_at_coords(volume: torch.Tensor, coords: torch.Tensor, mode: str = "nearest") -> torch.Tensor:
    """Read a ``(D, H, W)`` volume at ``(N, 3, h, w)`` coordinates in the ``[-1, 1]`` frame.

    Args:
        volume: the volume.
        coords: ``(d, h, w)`` locations.
        mode: ``"nearest"`` or ``"bilinear"``.

    Returns:
        ``(N, h, w)`` values; locations outside the volume read 0.
    """
    D, H, W = volume.shape
    n = coords.shape[0]
    grid = coords.flip(1).permute(0, 2, 3, 1).unsqueeze(1)     # grid_sample takes (x, y, z) = (w, h, d)
    vol = volume[None, None].expand(n, 1, D, H, W)
    return F.grid_sample(vol, grid, mode=mode, padding_mode="zeros", align_corners=True)[:, 0, 0]


def render_at_pose(volume: torch.Tensor, pose: Pose, lattice: torch.Tensor) -> torch.Tensor:
    """The ``(B, 1, h, w)`` slices of a ``(D, H, W)`` volume at ``pose`` on ``lattice``, differentiable in the pose."""
    grid = voxel_to_normalised(pose.apply(lattice), tuple(volume.shape))
    return sample_at_coords(volume, grid, mode="bilinear").unsqueeze(1)


def pose_error(a: Pose, b: Pose) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotation angle in degrees and centre distance in voxels between two batches of poses, each ``(B,)``."""
    cos = (torch.einsum("bij,bij->b", a.R, b.R) - 1) / 2
    drot_deg = torch.rad2deg(torch.arccos(cos.clamp(-1.0, 1.0)))
    return drot_deg, (a.t - b.t).norm(dim=1)


def pose_rms(a: Pose, b: Pose, lattice: torch.Tensor) -> torch.Tensor:
    """RMS distance in voxels between where two batches of poses put the pixels of ``lattice``, ``(B,)``."""
    delta = a.apply(lattice) - b.apply(lattice)
    return delta.pow(2).sum(dim=1).mean(dim=(1, 2)).sqrt()


def svd_project(m: torch.Tensor) -> torch.Tensor:
    """The nearest rotation to each of ``(B, 3, 3)`` matrices, ``U diag(1, 1, det(U V^T)) V^T``."""
    U, _, Vh = torch.linalg.svd(m)
    det = torch.det(U @ Vh)
    Vh = torch.cat([Vh[:, :2], det.view(-1, 1, 1) * Vh[:, -1:]], dim=1)
    return U @ Vh


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``(B, 3, 3)`` from axis-angle vectors ``(B, 3)`` in radians (Rodrigues)."""
    B = omega.shape[0]
    theta = (omega.pow(2).sum(dim=1, keepdim=True) + 1e-12).sqrt()
    wx, wy, wz = omega[:, 0], omega[:, 1], omega[:, 2]
    zero = torch.zeros_like(wx)
    K = torch.stack([zero, -wz, wy, wz, zero, -wx, -wy, wx, zero], dim=1).reshape(B, 3, 3)
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand(B, 3, 3)
    a = (theta.sin() / theta).view(B, 1, 1)
    b = ((1 - theta.cos()) / theta.pow(2)).view(B, 1, 1)
    return eye + a * K + b * (K @ K)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``(B, 3, 3)`` from quaternions ``(B, 4)``, real part first, of any non-zero length."""
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)
