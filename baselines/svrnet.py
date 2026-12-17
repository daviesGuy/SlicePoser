"""SVRnet (Hou et al., 2018): a PyTorch port of the authors' anchor-point path.

Source: github.com/farrell236/SVRnet at commit ff9d3ab (Benjamin Hou, MIT licence, see
baselines/licenses/SVRnet.txt; TensorFlow 1.13); the line numbers below refer to it. Ported: the labels of ``generate_fetal.py:93-95``, the
input of ``train_svrnet.py:94`` and ``:150``, the loss of ``:168-179`` and the pose of
``evaluate_ifind.py:50-74`` and ``:208-209``. The network is `svrnet_inception.InceptionV3Slim`.

Two steps come from the paper (TMI 2018, Fig. 1, step V), not from the code: each slice is
read at the training scale and centred on its tissue before the network. Both are undone on
the predicted pose.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from geometry import Pose, voxel_to_normalised
from svrnet_inception import InceptionV3Slim

SLICE = 120               # their slice side (generate_fetal.py:79)
NET_SIZE = 224            # their network input side (train_svrnet.py:150)
PIXEL_MAX = 255.0         # their slices are read in [0, 1] and multiplied by 255 (train_svrnet.py:94)
TISSUE_THRESHOLD = 0.02   # ours: a pixel above this, on the [0, 1] patch, is tissue for the centring
SCALE_TOLERANCE = 1e-6    # a read scale this close to the training scale is not resampled


def anchor_points(pose: Pose, size: int, origin: torch.Tensor) -> torch.Tensor:
    """Their 3 anchor-point labels of each patch: 2 corners of the first row and the centre.

    Args:
        pose: the patches' poses, batched to B.
        size: patch side in pixels; half of it is their unit, the 60 of a 120 px slice.
        origin: ``(3,)`` the volume centre in voxels, their cube centre.

    Returns:
        ``(B, 3, 3)`` rows AP1, AP2, AP3 in half-widths from the origin.
    """
    unit = pose.s * size / 2
    centre = (pose.t - origin) / unit[:, None]
    row, col = pose.R[:, :, 1], pose.R[:, :, 2]
    # Their (x, y) is our (column, row): AP1 at (-60, -60), AP3 at (60, -60), over 60.
    return torch.stack([centre - row - col, centre, centre - row + col], 1)


def matrix_from_anchor_points(ap1: torch.Tensor, ap2: torch.Tensor, ap3: torch.Tensor) -> torch.Tensor:
    """Their rotation from 3 anchor points, batched: columns x, y and z of the plane.

    Args:
        ap1: ``(B, 3)`` first-row left corner.
        ap2: ``(B, 3)`` centre.
        ap3: ``(B, 3)`` first-row right corner.

    Returns:
        ``(B, 3, 3)`` their ``R_recon``.
    """
    v1 = ap3 - ap1
    v2 = ap2 - ap1
    n1 = torch.linalg.cross(v1, v2, dim=-1)
    n2 = torch.linalg.cross(n1, v1, dim=-1)
    unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)  # noqa: E731
    return torch.stack([unit(v1), unit(n2), unit(n1)], dim=-1)


def anchors_to_pose(anchors: torch.Tensor, s: torch.Tensor, size: int, origin: torch.Tensor) -> Pose:
    """Our pose from anchor points: their rotation and their translation, in our frame.

    Args:
        anchors: ``(B, 3, 3)`` rows AP1, AP2, AP3.
        s: ``(B,)`` voxels per patch pixel of the patch the anchors describe.
        size: patch side in pixels.
        origin: ``(3,)`` the volume centre in voxels.

    Returns:
        The `Pose`, with columns (normal, row, col) = (-z, y, x) of theirs.
    """
    xyz = matrix_from_anchor_points(anchors[:, 0], anchors[:, 1], anchors[:, 2])
    R = torch.stack([-xyz[..., 2], xyz[..., 1], xyz[..., 0]], dim=-1)
    t = anchors[:, 1] * (s * size / 2)[:, None] + origin   # their tx = AP2 x 60
    return Pose(R=R, t=t, s=s)


def ap_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Their loss: ``tf.nn.l2_loss`` of each anchor point, summed, so half the sum of squares.

    Args:
        pred: ``(B, 3, 3)`` predicted anchor points.
        target: ``(B, 3, 3)`` their labels.

    Returns:
        The scalar loss, summed over the batch as theirs is.
    """
    return 0.5 * (pred - target).pow(2).sum()


def resize_images_tf1(images: torch.Tensor, size: int) -> torch.Tensor:
    """``tf.image.resize_images`` of TF 1.13: bilinear, ``align_corners=False``, no half-pixel centres.

    Args:
        images: ``(B, C, H, W)`` images.
        size: output side in pixels.

    Returns:
        ``(B, C, size, size)`` images; output pixel ``o`` reads input ``o * H / size``.
    """
    def taps(n_in: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src = torch.arange(size, device=images.device, dtype=torch.float32) * (n_in / size)
        low = src.floor().long()
        return low, (low + 1).clamp(max=n_in - 1), (src - low).to(images.dtype)

    y_low, y_high, y_lerp = taps(images.shape[-2])
    x_low, x_high, x_lerp = taps(images.shape[-1])
    top, bottom = images[..., y_low, :], images[..., y_high, :]
    rows = top + (bottom - top) * y_lerp[:, None]
    left, right = rows[..., x_low], rows[..., x_high]
    return left + (right - left) * x_lerp


def rescale_patches(patches: torch.Tensor, s_in: torch.Tensor, s_out: float) -> torch.Tensor:
    """Resample each patch about its centre from ``s_in`` to ``s_out`` voxels per pixel.

    Args:
        patches: ``(B, 1, S, S)`` patches.
        s_in: ``(B,)`` voxels per pixel each patch was read at.
        s_out: voxels per pixel to read them at.

    Returns:
        ``(B, 1, S, S)`` patches, zero where they leave the input; rows already at
        ``s_out`` are returned unchanged.
    """
    zoom = s_out / s_in
    rows = ((zoom - 1).abs() > SCALE_TOLERANCE).nonzero().flatten()
    if rows.numel() == 0:
        return patches
    theta = torch.zeros(rows.numel(), 2, 3, device=patches.device, dtype=patches.dtype)
    theta[:, 0, 0] = theta[:, 1, 1] = zoom[rows]
    grid = F.affine_grid(theta, list(patches[rows].shape), align_corners=True)
    out = patches.clone()
    out[rows] = F.grid_sample(patches[rows], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return out


def tissue_shift(patches: torch.Tensor, threshold: float = TISSUE_THRESHOLD) -> torch.Tensor:
    """The whole-pixel offset of each patch's tissue centroid from the patch centre.

    Args:
        patches: ``(B, 1, S, S)`` patches in ``[0, 1]``.
        threshold: a pixel above this is tissue.

    Returns:
        ``(B, 2)`` int64 ``(row, col)`` offsets; zero for a patch with no tissue.
    """
    size = patches.shape[-1]
    tissue = (patches[:, 0] > threshold).to(patches.dtype)
    count = tissue.sum((1, 2))
    offsets = torch.arange(size, device=patches.device, dtype=patches.dtype) - (size - 1) / 2
    row = (tissue.sum(2) * offsets).sum(1) / count.clamp_min(1)
    col = (tissue.sum(1) * offsets).sum(1) / count.clamp_min(1)
    shift = torch.stack([row, col], 1).round().long()
    return shift.masked_fill((count == 0)[:, None], 0)


def shift_patches(patches: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Move each patch by whole pixels so that pixel ``(i, j)`` shows input ``(i + di, j + dj)``.

    Args:
        patches: ``(B, 1, S, S)`` patches.
        shift: ``(B, 2)`` int64 ``(di, dj)``.

    Returns:
        ``(B, 1, S, S)`` patches, zero where they read outside the input.
    """
    n, _, size, _ = patches.shape
    span = torch.arange(size, device=patches.device)
    rows = span[None] + shift[:, :1]
    cols = span[None] + shift[:, 1:]
    valid = ((rows >= 0) & (rows < size))[:, :, None] & ((cols >= 0) & (cols < size))[:, None, :]
    batch = torch.arange(n, device=patches.device)[:, None, None]
    out = patches[batch, 0, rows.clamp(0, size - 1)[:, :, None], cols.clamp(0, size - 1)[:, None, :]]
    return (out * valid).unsqueeze(1)


def shift_pose(pose: Pose, shift: torch.Tensor) -> Pose:
    """The pose of a patch moved by `shift_patches`: its centre moves in the plane.

    Args:
        pose: the poses before the move, batched to B.
        shift: ``(B, 2)`` the ``(di, dj)`` passed to `shift_patches`; negate it to undo.

    Returns:
        The moved `Pose`; ``R`` and ``s`` are unchanged.
    """
    d = shift.to(pose.t.dtype)
    t = pose.t + pose.s[:, None] * (pose.R[:, :, 1] * d[:, :1] + pose.R[:, :, 2] * d[:, 1:])
    return Pose(R=pose.R, t=t, s=pose.s)


class SVRNet(nn.Module):
    """SVRnet on 256-pixel slices, with the interface of `model.PoseRegressor`."""

    def __init__(self, volume_shape: tuple[int, int, int], scale: float, patch: int = 256,
                 centre: bool = True, tissue_threshold: float = TISSUE_THRESHOLD) -> None:
        """Build the network for one training volume.

        Args:
            volume_shape: ``(D, H, W)`` of the training volume.
            scale: voxels per patch pixel of every training patch.
            patch: side of our patch in pixels.
            centre: centre each patch on its tissue before the network.
            tissue_threshold: the centring's tissue threshold.
        """
        super().__init__()
        self.net = InceptionV3Slim(num_classes=9, in_chans=1)
        self.volume_shape = tuple(volume_shape)
        self.scale = float(scale)
        self.patch = patch
        self.centre = centre
        self.tissue_threshold = tissue_threshold
        origin = torch.tensor([(n - 1) / 2 for n in self.volume_shape], dtype=torch.float32)
        self.register_buffer("origin", origin, persistent=False)

    def prepare(self, patches: torch.Tensor, log_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn our patches into their input: training scale, centred, 120 px, x 255, 224 px.

        Args:
            patches: ``(B, 1, patch, patch)`` patches in ``[0, 1]``.
            log_s: ``(B,)`` log of the known voxels per pixel of each patch.

        Returns:
            ``(images, shift)``: ``(B, 1, 224, 224)`` network input and the ``(B, 2)``
            centring shift, zero when centring is off.
        """
        x = rescale_patches(patches, log_s.exp(), self.scale)
        shift = torch.zeros(x.shape[0], 2, dtype=torch.long, device=x.device)
        if self.centre:
            shift = tissue_shift(x, self.tissue_threshold)
            x = shift_patches(x, shift)
        x = F.adaptive_avg_pool2d(x, SLICE) * PIXEL_MAX
        return resize_images_tf1(x, NET_SIZE), shift

    def anchors(self, images: torch.Tensor) -> torch.Tensor:
        """Predict the anchor points, split as their ``tf.split(y_pred, 3, axis=1)``.

        Args:
            images: ``(B, 1, 224, 224)`` from `prepare`.

        Returns:
            ``(B, 3, 3)`` rows AP1, AP2, AP3.
        """
        return self.net(images).view(-1, 3, 3)

    def targets(self, pose: Pose, shift: torch.Tensor) -> torch.Tensor:
        """The anchor-point labels of the network input that `prepare` built from patches at ``pose``.

        Args:
            pose: the patches' poses, batched to B.
            shift: ``(B, 2)`` the centring shift from `prepare`.

        Returns:
            ``(B, 3, 3)`` labels.
        """
        at_scale = Pose(R=pose.R, t=pose.t, s=torch.full_like(pose.s, self.scale))
        return anchor_points(shift_pose(at_scale, shift), self.patch, self.origin)

    def pose(self, anchors: torch.Tensor, shift: torch.Tensor, log_s: torch.Tensor) -> Pose:
        """The pose of the input patches from predicted anchor points: the inverse of `targets`.

        Args:
            anchors: ``(B, 3, 3)`` predicted anchor points.
            shift: ``(B, 2)`` the centring shift from `prepare`.
            log_s: ``(B,)`` log of the known voxels per pixel of each input patch.

        Returns:
            The `Pose` of each input patch, with its known scale.
        """
        at_scale = anchors_to_pose(anchors, torch.full_like(log_s, self.scale), self.patch, self.origin)
        moved = shift_pose(at_scale, -shift)
        return Pose(R=moved.R, t=moved.t, s=log_s.exp())

    def forward(self, patches: torch.Tensor, log_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict as `model.PoseRegressor` does: ``(B, 3, 3)`` rotations and ``(B, 3)`` centres in the ``[-1, 1]`` frame.

        Args:
            patches: ``(B, 1, patch, patch)`` slices in ``[0, 1]``.
            log_s: ``(B,)`` log of the known voxels per pixel.
        """
        images, shift = self.prepare(patches, log_s)
        pose = self.pose(self.anchors(images), shift, log_s)
        return pose.R, voxel_to_normalised(pose.t.view(-1, 3, 1, 1), self.volume_shape).view(-1, 3)


def build_svrnet(ckpt: dict) -> SVRNet:
    """Rebuild the network a `train_svrnet.py` checkpoint holds, weights loaded.

    Args:
        ckpt: the loaded checkpoint dict.

    Returns:
        The `SVRNet` on the CPU.
    """
    net = SVRNet(ckpt["volume_shape"], ckpt["scale"], ckpt["patch"], ckpt["centre"], ckpt["tissue_threshold"])
    net.load_state_dict(ckpt["state_dict"])
    return net


def load_svrnet(path: str, device: str) -> tuple[SVRNet, dict]:
    """Load a `train_svrnet.py` checkpoint for inference.

    Args:
        path: the checkpoint.
        device: device to put the network on.

    Returns:
        ``(net, ckpt)``: the network in eval mode, as their ``is_training=False``, and the dict.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return build_svrnet(ckpt).to(device).eval(), ckpt
