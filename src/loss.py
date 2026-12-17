"""The training loss and the pose errors reported beside it."""

import torch

from geometry import Pose, pixel_lattice, pose_error, pose_rms, svd_project


def lever_arm(h: int, w: int) -> float:
    """The RMS distance of a ``h x w`` slice's pixels from its centre, in pixels (104.5 for 256 x 256)."""
    return pixel_lattice(h, w, "cpu").pow(2).sum(dim=1).mean().sqrt().item()


def pose_loss(m: torch.Tensor, t_vox: torch.Tensor, true: Pose, lever: float) -> tuple[torch.Tensor, dict]:
    """``||M - R||_F^2 + ||t - t_true||^2 / lever^2``, averaged over the batch.

    Args:
        m: ``(B, 3, 3)`` raw rotation matrices from the network, not projected.
        t_vox: ``(B, 3)`` predicted centres in voxels.
        true: the true poses.
        lever: `lever_arm` of the slice, in voxels.

    Returns:
        ``(loss, parts)``: the loss, and the detached means of its ``"rot"`` and ``"trans"`` terms.
    """
    rot = (m - true.R).pow(2).sum(dim=(1, 2))
    trans = (t_vox - true.t).pow(2).sum(dim=1) / lever**2
    return (rot + trans).mean(), {"rot": rot.mean().detach(), "trans": trans.mean().detach()}


@torch.no_grad()
def pose_metrics(m: torch.Tensor, t_vox: torch.Tensor, true: Pose, lattice: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-slice errors: rotation (degrees), centre (voxels) and RMS pixel displacement over ``lattice`` (voxels).

    Args:
        m: ``(B, 3, 3)`` raw rotation matrices, projected here.
        t_vox: ``(B, 3)`` predicted centres in voxels.
        true: the true poses; their scale is the predicted one.
        lattice: ``(1, 3, H, W)`` slice lattice.

    Returns:
        ``drot_deg``, ``dt_vox`` and ``rms_vox``, each ``(B,)``.
    """
    pred = Pose(svd_project(m), t_vox, true.s)
    drot_deg, dt_vox = pose_error(pred, true)
    return {"drot_deg": drot_deg, "dt_vox": dt_vox, "rms_vox": pose_rms(pred, true, lattice)}
