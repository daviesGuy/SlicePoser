"""Tests of the SVRnet port (svrnet.py)."""

import numpy as np
import torch

from geometry import Pose, pixel_lattice, pose_rms
from model import predict_pose
from sampler import sample_slices
from svrnet import (
    SVRNet, anchor_points, anchors_to_pose, ap_loss, matrix_from_anchor_points, resize_images_tf1,
    rescale_patches, shift_patches, shift_pose, tissue_shift,
)

SHAPE = (40, 48, 44)
PATCH = 64


def _their_matrix_from_anchor_points(AP1, AP2, AP3):
    """Their function, verbatim from evaluate_ifind.py:50-74 at ff9d3ab, as the reference."""
    v1 = AP3 - AP1
    v2 = AP2 - AP1
    n1 = np.cross(v1, v2)
    n2 = np.cross(n1, v1)

    v1_norm = v1 / np.linalg.norm(v1)  # x
    n2_norm = n2 / np.linalg.norm(n2)  # y
    n1_norm = n1 / np.linalg.norm(n1)  # z

    R_recon = np.zeros([3, 3])
    R_recon[0, 0] = v1_norm[0]
    R_recon[0, 1] = n2_norm[0]
    R_recon[0, 2] = n1_norm[0]
    R_recon[1, 0] = v1_norm[1]
    R_recon[1, 1] = n2_norm[1]
    R_recon[1, 2] = n1_norm[1]
    R_recon[2, 0] = v1_norm[2]
    R_recon[2, 1] = n2_norm[2]
    R_recon[2, 2] = n1_norm[2]

    return R_recon


def _poses(n: int, seed: int, scale: float = 1.0, spread: float = 4.0) -> Pose:
    """``n`` seeded poses: any rotation, centres within ``spread`` voxels of the volume centre."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, 3, 3, generator=g))
    q[:, :, 0] *= torch.linalg.det(q).unsqueeze(1)
    t = _origin() + spread * (2 * torch.rand(n, 3, generator=g) - 1)
    return Pose(R=q, t=t, s=torch.full((n,), scale))


def _origin() -> torch.Tensor:
    """The volume centre in voxels."""
    return torch.tensor([(n - 1) / 2 for n in SHAPE])


def _volume(seed: int = 0) -> torch.Tensor:
    """A smooth blob volume in [0, 1] with a zero background outside an ellipsoid."""
    g = torch.Generator().manual_seed(seed)
    grid = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, n) for n in SHAPE], indexing="ij"))
    volume = torch.zeros(SHAPE)
    for _ in range(6):
        centre = 0.6 * (2 * torch.rand(3, 1, 1, 1, generator=g) - 1)
        volume += torch.exp(-((grid - centre) ** 2).sum(0) / 0.08)
    inside = (grid ** 2).sum(0) < 0.8
    return volume / volume.max() * inside + 0.1 * inside


def test_anchor_points_are_two_first_row_corners_and_the_centre() -> None:
    """AP2 is the centre; AP1 and AP3 sit at their (-1, -1) and (1, -1) of the plane, in the plane."""
    pose = _poses(6, seed=1, scale=1.3)
    anchors = anchor_points(pose, PATCH, _origin())
    unit = 1.3 * PATCH / 2
    assert torch.allclose(anchors[:, 1], (pose.t - _origin()) / unit)
    row, col = pose.R[:, :, 1], pose.R[:, :, 2]
    assert torch.allclose(anchors[:, 2] - anchors[:, 0], 2 * col, atol=1e-6)
    assert torch.allclose(anchors[:, 1] - anchors[:, 0], row + col, atol=1e-6)
    normal = pose.R[:, :, 0]
    assert torch.allclose(((anchors[:, 0] - anchors[:, 1]) * normal).sum(1), torch.zeros(6), atol=1e-6)


def test_matrix_matches_their_function() -> None:
    """The batched rotation equals theirs, run on the same points."""
    rng = np.random.default_rng(2)
    points = rng.normal(size=(8, 3, 3))
    ours = matrix_from_anchor_points(*torch.from_numpy(points).unbind(1)).numpy()
    for k in range(8):
        assert np.allclose(ours[k], _their_matrix_from_anchor_points(*points[k]), atol=1e-12)


def test_anchors_round_trip_to_the_pose() -> None:
    """Pose to anchors to pose is exact: their recovery reads our labels back."""
    pose = _poses(16, seed=3, scale=0.8, spread=15.0)
    back = anchors_to_pose(anchor_points(pose, PATCH, _origin()), pose.s, PATCH, _origin())
    assert torch.allclose(back.R, pose.R, atol=1e-5)
    assert torch.allclose(back.t, pose.t, atol=1e-4)


def test_noisy_anchors_still_give_a_rotation() -> None:
    """Off-triangle anchors, as a network predicts them, still give an orthonormal R with det +1."""
    pose = _poses(16, seed=4)
    noise = torch.randn(16, 3, 3, generator=torch.Generator().manual_seed(5))
    noisy = anchor_points(pose, PATCH, _origin()) + 0.2 * noise
    R = anchors_to_pose(noisy, pose.s, PATCH, _origin()).R
    assert torch.allclose(R.transpose(1, 2) @ R, torch.eye(3).expand(16, 3, 3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(16), atol=1e-5)


def test_ap_loss_is_their_sum_of_three_l2_losses() -> None:
    """tf.nn.l2_loss is half the sum of squares; their loss sums it over the 3 points and the batch."""
    pred, target = torch.randn(4, 3, 3), torch.randn(4, 3, 3)
    their = sum(0.5 * ((pred[:, k] - target[:, k]) ** 2).sum() for k in range(3))
    assert torch.allclose(ap_loss(pred, target), their)
    assert ap_loss(target, target) == 0


def test_resize_matches_the_tf1_formula() -> None:
    """Each output pixel o reads input o * in / out, lerped between floor and the next pixel, clamped."""
    images = torch.rand(2, 1, 7, 7)
    out = resize_images_tf1(images, 12)
    scale = 7 / 12
    expected = torch.zeros(2, 1, 12, 12)
    for y in range(12):
        in_y = y * scale
        top, bottom, y_lerp = int(np.floor(in_y)), min(int(np.floor(in_y)) + 1, 6), in_y - np.floor(in_y)
        for x in range(12):
            in_x = x * scale
            left, right, x_lerp = int(np.floor(in_x)), min(int(np.floor(in_x)) + 1, 6), in_x - np.floor(in_x)
            tl, tr = images[..., top, left], images[..., top, right]
            bl, br = images[..., bottom, left], images[..., bottom, right]
            upper = tl + (tr - tl) * x_lerp
            lower = bl + (br - bl) * x_lerp
            expected[..., y, x] = upper + (lower - upper) * y_lerp
    assert torch.allclose(out, expected, atol=1e-6)


def test_rescale_reads_the_patch_at_the_new_scale() -> None:
    """A patch read at 1.0 and rescaled to 0.5 matches the patch read at 0.5; at its own scale it is unchanged."""
    volume = _volume()
    pose = _poses(3, seed=6, scale=1.0)
    coarse = sample_slices(volume, pose, PATCH)
    fine = sample_slices(volume, Pose(pose.R, pose.t, torch.full((3,), 0.5)), PATCH)
    assert rescale_patches(coarse, pose.s, 1.0) is coarse
    error = (rescale_patches(coarse, pose.s, 0.5) - fine).abs().mean() / fine.abs().mean()
    assert error < 0.02


def test_shifted_patch_is_the_patch_at_the_shifted_pose() -> None:
    """shift_patches moves the content; shift_pose moves the centre to match, to interpolation error."""
    volume = _volume()
    pose = _poses(4, seed=7, scale=0.7)
    shift = torch.tensor([[3, -5], [0, 0], [-7, 2], [10, 9]])
    patches = sample_slices(volume, pose, PATCH)
    moved = shift_pose(pose, shift)
    reread = sample_slices(volume, moved, PATCH)
    shifted = shift_patches(patches, shift)
    inner = (slice(None), slice(None), slice(12, PATCH - 12), slice(12, PATCH - 12))
    assert (shifted[inner] - reread[inner]).abs().max() < 1e-4
    assert torch.allclose(shift_pose(moved, -shift).t, pose.t, atol=1e-5)


def test_tissue_shift_centres_the_tissue() -> None:
    """After the shift, the tissue centroid lies within half a pixel of the patch centre."""
    patches = torch.zeros(2, 1, PATCH, PATCH)
    patches[0, 0, 5:20, 30:50] = 0.7
    patches[1, 0, 40:60, 2:9] = 0.4
    shift = tissue_shift(patches)
    centred = shift_patches(patches, shift)
    offsets = torch.arange(PATCH, dtype=torch.float32) - (PATCH - 1) / 2
    for k in range(2):
        tissue = (centred[k, 0] > 0).float()
        row = (tissue.sum(1) * offsets).sum() / tissue.sum()
        col = (tissue.sum(0) * offsets).sum() / tissue.sum()
        assert abs(row) <= 0.5 and abs(col) <= 0.5
    assert torch.equal(tissue_shift(torch.zeros(1, 1, PATCH, PATCH)), torch.zeros(1, 2, dtype=torch.long))


def test_pose_inverts_targets_with_rescale_and_centring() -> None:
    """The labels of a prepared patch, read back as a pose, give the pose of the input patch."""
    net = SVRNet(SHAPE, scale=1.0, patch=PATCH)
    pose = _poses(5, seed=8, scale=1.0, spread=6.0)
    shift = torch.tensor([[2, -3], [0, 0], [5, 5], [-4, 1], [7, -6]])
    back = net.pose(net.targets(pose, shift), shift, pose.s.log())
    assert torch.allclose(back.R, pose.R, atol=1e-5)
    assert torch.allclose(back.t, pose.t, atol=1e-4)
    assert torch.equal(back.s, pose.s)


def test_forward_has_the_pose_regressor_interface() -> None:
    """predict_pose takes the network unchanged: a rotation, a centre and the given scale come back."""
    net = SVRNet(SHAPE, scale=1.0, patch=PATCH)
    pose = _poses(3, seed=9, scale=1.0)
    patches = sample_slices(_volume(), pose, PATCH)
    pred = predict_pose(net, torch.nn.Identity(), patches, SHAPE, 1.0)
    assert torch.allclose(pred.R.transpose(1, 2) @ pred.R, torch.eye(3).expand(3, 3, 3), atol=1e-4)
    assert torch.allclose(pred.s, pose.s)
    assert pose_rms(pred, pose, pixel_lattice(PATCH, PATCH, torch.device("cpu"))).isfinite().all()


def test_gradient_reaches_the_first_conv() -> None:
    """The anchor-point loss trains the stem: the first conv gets a nonzero gradient."""
    net = SVRNet(SHAPE, scale=1.0, patch=PATCH)
    pose = _poses(2, seed=10, scale=1.0)
    patches = sample_slices(_volume(), pose, PATCH)
    images, shift = net.prepare(patches, pose.s.log())
    assert images.shape == (2, 1, 224, 224) and images.max() > 1.0   # read x 255
    ap_loss(net.anchors(images), net.targets(pose, shift)).backward()
    assert net.net.Conv2d_1a_3x3.conv.weight.grad.abs().sum() > 0
