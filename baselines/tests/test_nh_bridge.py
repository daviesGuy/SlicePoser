"""Tests of the bridge to the Needles & Haystacks format (nh_bridge.py).

The cross-render tests call their slice sampler, which writes the 256 KB file
``/tmp/g_s_slice``.
"""

import numpy as np
import torch
import torch.nn.functional as F

import nh_upstream  # noqa: F401  -- before any import of their packages
from nh_bridge import (
    MATCHER_ORIGIN,
    SAMPLER_ORIGIN,
    nh_to_pose,
    patch_to_slice,
    pose_to_nh,
    volume_to_cube,
)
from nh_rs2v_dataset.utils.sampling import sample_slice
from nh_rs2v_dataset.utils.transforms import S2VTransform
from geometry import Pose
from sampler import sample_slices

SIZE, PATCH = 128, 256


def _poses(n: int, shape: tuple[int, int, int], scales: tuple[float, float], spread: float, seed: int) -> Pose:
    """``n`` seeded poses: any rotation, centres within ``spread`` voxels of the volume centre."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, 3, 3, generator=g))
    q[:, :, 0] *= torch.linalg.det(q).unsqueeze(1)              # QR gives det +/-1; force rotations
    center = (torch.tensor(shape, dtype=torch.float32) - 1) / 2
    t = center + spread * (2 * torch.rand(n, 3, generator=g) - 1)
    s = scales[0] + (scales[1] - scales[0]) * torch.rand(n, generator=g)
    return Pose(R=q, t=t, s=s)


def _ramp(shape: tuple[int, int, int]) -> torch.Tensor:
    """A volume linear in each axis, with a different slope per axis. Linear reads of it are exact."""
    d, h, w = torch.meshgrid(*[torch.arange(n, dtype=torch.float32) for n in shape], indexing="ij")
    return 0.2 + 0.002 * d + 0.003 * h + 0.001 * w


def _blobs(shape: tuple[int, int, int], seed: int) -> torch.Tensor:
    """A smooth random volume with no symmetry, tapered to zero at its faces."""
    g = torch.Generator().manual_seed(seed)
    coarse = torch.rand(1, 1, 8, 10, 9, generator=g)
    volume = F.interpolate(coarse, size=shape, mode="trilinear", align_corners=True)[0, 0]
    for axis, n in enumerate(shape):
        x = torch.arange(n, dtype=torch.float32)
        taper = (torch.minimum(x, n - 1 - x) / 20).clamp(max=1)
        volume = volume * taper.view([-1 if a == axis else 1 for a in range(3)])
    return volume


def _their_slices(cube: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Their sampler's read of the cube at each ``A``, as the optimiser calls it."""
    cube_np = cube.numpy()
    reads = [sample_slice(cube_np, a.double().numpy(), SIZE, interpolation_order=1, inverted_A=True) for a in A]
    return torch.from_numpy(np.stack(reads)).float()


def test_cube_is_centred_isotropic_and_zero_outside() -> None:
    """A volume of ones lands in the middle of the cube at one scale, with zeros around it."""
    volume = torch.ones(60, 120, 90)
    cube, frame = volume_to_cube(volume, SIZE)
    assert cube.shape == (SIZE, SIZE, SIZE), cube.shape
    assert frame.k == SIZE / 120
    # The short axes are padded: 32 cube voxels each side of axis 0, 16 of axis 2.
    assert cube[:30].abs().max() == 0 and cube[-30:].abs().max() == 0
    assert cube[:, :, :14].abs().max() == 0 and cube[:, :, -14:].abs().max() == 0
    assert torch.allclose(cube[36:92, 4:124, 20:108], torch.ones(56, 120, 88), atol=1e-5)
    # One scale on every axis: the cube holds k^3 times the volume's sum.
    assert abs(float(cube.sum()) / frame.k**3 / volume.numel() - 1) < 0.01


def test_round_trip_returns_the_pose() -> None:
    """pose -> theirs -> pose is the identity, for both origins."""
    shape = (315, 362, 284)
    _, frame = volume_to_cube(torch.zeros(shape), SIZE, oversample=1)
    pose = _poses(16, shape, (0.5, 2.0), 60.0, seed=0)
    for origin in (SAMPLER_ORIGIN, MATCHER_ORIGIN):
        R, T, S, _ = pose_to_nh(pose, frame, PATCH, origin)
        back = nh_to_pose(R, T, S, frame, PATCH, origin)
        assert torch.equal(back.R, pose.R)
        assert (back.t - pose.t).abs().max() < 1e-3, (back.t - pose.t).abs().max()
        assert torch.allclose(back.s, pose.s, rtol=1e-5)


def test_their_rotation_is_proper() -> None:
    """Their R is a rotation whose third column is the normal x cross y."""
    shape = (90, 120, 100)
    _, frame = volume_to_cube(torch.zeros(shape), SIZE, oversample=1)
    R, _, _, _ = pose_to_nh(_poses(16, shape, (0.5, 2.0), 10.0, seed=1), frame, PATCH, SAMPLER_ORIGIN)
    assert torch.allclose(torch.linalg.det(R), torch.ones(16), atol=1e-5)
    assert torch.allclose(torch.linalg.cross(R[:, :, 0], R[:, :, 1]), R[:, :, 2], atol=1e-5)


def test_matrix_equals_their_transform() -> None:
    """Our batched A is the A their own S2VTransform builds from the same R, T, S."""
    shape = (90, 120, 100)
    _, frame = volume_to_cube(torch.zeros(shape), SIZE, oversample=1)
    R, T, S, A = pose_to_nh(_poses(16, shape, (0.5, 2.0), 10.0, seed=2), frame, PATCH, MATCHER_ORIGIN)
    for i in range(16):
        theirs = S2VTransform.from_RTS(SIZE, R[i].double().numpy(), T[i].double().numpy(), S[i].double().numpy())
        assert np.allclose(A[i].numpy(), theirs.get_A(), atol=1e-3), i


def test_cross_render_is_exact_on_a_ramp() -> None:
    """Their sampler on the cube reads the values our sampler reads on the volume.

    A linear volume makes every step exact, so any error in axis order, handedness,
    scale or offset shows as a value difference.
    """
    shape = (90, 120, 100)
    volume = _ramp(shape)
    cube, frame = volume_to_cube(volume, SIZE)
    pose = _poses(16, shape, (0.12, 0.2), 3.0, seed=3)           # every patch stays inside the volume
    patches = sample_slices(volume, pose, PATCH)
    ours = patch_to_slice(patches, SIZE)[:, 0]

    _, _, _, A = pose_to_nh(pose, frame, PATCH, SAMPLER_ORIGIN)
    assert (_their_slices(cube, A) - ours).abs().max() < 1e-4

    # The network's origin is half a cube voxel away on each axis; their sampler does not use it.
    _, _, _, A_matcher = pose_to_nh(pose, frame, PATCH, MATCHER_ORIGIN)
    assert (_their_slices(cube, A_matcher) - ours).abs().max() > 1e-3


def test_cross_render_matches_on_a_textured_volume() -> None:
    """With a downsampling cube and any rotation, the two reads show the same image."""
    shape = (150, 200, 170)
    volume = _blobs(shape, seed=4)
    cube, frame = volume_to_cube(volume, SIZE)
    pose = _poses(16, shape, (0.3, 0.6), 15.0, seed=5)
    patches = sample_slices(volume, pose, PATCH)
    ours = patch_to_slice(patches, SIZE)[:, 0]
    _, _, _, A = pose_to_nh(pose, frame, PATCH, SAMPLER_ORIGIN)
    theirs = _their_slices(cube, A)
    for i in range(16):
        r = float(torch.corrcoef(torch.stack([ours[i].flatten(), theirs[i].flatten()]))[0, 1])
        assert r > 0.99, (i, r)
