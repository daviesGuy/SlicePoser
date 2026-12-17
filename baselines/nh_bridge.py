"""Bridge between our geometry and the Needles & Haystacks problem format.

Ours: a ``(D, H, W)`` volume, a square patch and a `geometry.Pose`, ``y = s R x + t``
in voxels. Theirs: a ``size^3`` cube, a ``size x size`` slice and
``A = T R S Tc^-1``, which maps slice coordinates ``(x, y, 0)`` to cube coordinates.

Pure torch: this module imports none of their code.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from geometry import Pose, sample_at_coords, voxel_to_normalised

# Where their code puts the centre of cube voxel 0. Their slice sampler, which the
# optimiser uses, reads the cube at array indices. Their network and its
# supervision put voxel centres at half-integers.
SAMPLER_ORIGIN = 0.0
MATCHER_ORIGIN = 0.5


@dataclass
class CubeFrame:
    """Where a volume sits in their cube: ``cube_index = k * voxel + offset``.

    Args:
        k: cube voxels per volume voxel, the same on every axis.
        offset: ``(3,)`` cube index of volume voxel ``(0, 0, 0)``.
        size: cube side in voxels.
    """

    k: float
    offset: torch.Tensor
    size: int


def volume_to_cube(
    volume: torch.Tensor, size: int = 128, oversample: int = 3
) -> tuple[torch.Tensor, CubeFrame]:
    """Resample a volume into their cube: one isotropic scale, centred, zero outside.

    Args:
        volume: ``(D, H, W)`` prepared volume, background at zero.
        size: cube side in voxels.
        oversample: trilinear reads per cube voxel and axis, averaged against aliasing.

    Returns:
        ``(cube, frame)``: the ``(size, size, size)`` cube and its `CubeFrame`.
    """
    shape = torch.tensor(volume.shape, dtype=torch.float32, device=volume.device)
    k = size / float(shape.max())
    # Voxel v covers [k v, k (v + 1)) + pad between cube faces; offset says the
    # same in voxel-centre coordinates, where an integer is a voxel centre.
    pad = (size - k * shape) / 2
    offset = pad + (k - 1) / 2

    # `oversample` reads across each cube voxel, at the cube index of each read.
    n = size * oversample
    fine = (torch.arange(n, dtype=torch.float32, device=volume.device) + 0.5) / oversample - 0.5
    axes = [(fine - offset[axis]) / k for axis in range(3)]           # volume index of each read
    coords = torch.stack(torch.meshgrid(*axes, indexing="ij"))        # (3, n, n, n)
    coords = voxel_to_normalised(coords.permute(1, 0, 2, 3), tuple(volume.shape))
    reads = sample_at_coords(volume, coords, mode="bilinear")         # (n, n, n)
    cube = F.avg_pool3d(reads.reshape(1, 1, n, n, n), oversample)[0, 0]
    return cube, CubeFrame(k=k, offset=offset, size=size)


def patch_to_slice(patch: torch.Tensor, size: int = 128) -> torch.Tensor:
    """Average a square patch down to their slice size.

    Args:
        patch: ``(B, 1, S, S)`` patches, ``S`` a multiple of ``size``.
        size: their slice side in pixels.

    Returns:
        ``(B, 1, size, size)`` slices. The first image axis is their x, the second their y.
    """
    height, width = patch.shape[-2:]
    if height != width or height % size:
        raise ValueError(f"patch must be square with a side that is a multiple of {size}, got {height} x {width}")
    return F.avg_pool2d(patch, height // size)


def nh_scale(s: torch.Tensor, frame: CubeFrame, patch_px: int) -> torch.Tensor:
    """Their ``(B, 2)`` slice scale, cube voxels per slice pixel, of slices at ``s`` volume voxels per patch pixel."""
    scale = s * frame.k * patch_px / frame.size
    return torch.stack([scale, scale], dim=1)


def pose_to_nh(
    pose: Pose, frame: CubeFrame, patch_px: int, origin: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Express poses in their parametrisation, ``A = T R S Tc^-1``.

    Args:
        pose: ``B`` poses in voxels of the volume `volume_to_cube` read.
        frame: the `CubeFrame` of that volume.
        patch_px: side of the patch the pose reads, before `patch_to_slice`.
        origin: `SAMPLER_ORIGIN` or `MATCHER_ORIGIN`.

    Returns:
        ``(R, T, S, A)``: ``(B, 3, 3)`` rotations with columns (x, y, normal);
        ``(B, 3)`` slice centres in cube coordinates; ``(B, 2)`` cube voxels per
        slice pixel; ``(B, 4, 4)`` maps from slice ``(x, y, 0, 1)`` to the cube.
    """
    R = pose.R[:, :, [1, 2, 0]]          # ours are (normal, row, col); a cyclic shift keeps det +1
    T = frame.k * pose.t + frame.offset.to(pose.t) + origin
    S = nh_scale(pose.s, frame, patch_px)
    scale = S[:, 0]

    center = frame.size / 2              # their Tc: slice coordinates run from 0 to size
    A = torch.zeros(R.shape[0], 4, 4, dtype=R.dtype, device=R.device)
    A[:, :3, 0] = R[:, :, 0] * scale[:, None]
    A[:, :3, 1] = R[:, :, 1] * scale[:, None]
    A[:, :3, 2] = R[:, :, 2]
    A[:, :3, 3] = T - center * (A[:, :3, 0] + A[:, :3, 1])
    A[:, 3, 3] = 1
    return R, T, S, A


def nh_to_pose(
    R: torch.Tensor, T: torch.Tensor, S: torch.Tensor, frame: CubeFrame, patch_px: int, origin: float
) -> Pose:
    """Bring a solution in their parametrisation back to a `Pose` in volume voxels.

    Args:
        R: ``(B, 3, 3)`` rotations with columns (x, y, normal).
        T: ``(B, 3)`` slice centres in cube coordinates.
        S: ``(B, 2)`` cube voxels per slice pixel; the first column is used.
        frame: the `CubeFrame` of the volume.
        patch_px: side of the patch the returned pose reads.
        origin: `SAMPLER_ORIGIN` or `MATCHER_ORIGIN`, as the solution was found.

    Returns:
        ``B`` poses, the inverse of `pose_to_nh`.
    """
    return Pose(
        R=R[:, :, [2, 0, 1]],
        t=(T - origin - frame.offset.to(T)) / frame.k,
        s=S[:, 0] * frame.size / (frame.k * patch_px),
    )
