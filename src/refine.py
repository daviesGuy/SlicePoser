"""Multi-start refinement of predicted slice poses by intensity registration to the volume.

Maximises MI + 2 NGF between each slice and the volume cut at its pose, minus a robust
prior that keeps the pose near the network's prediction or one of its 180-degree turns.
Each slice starts from its prediction and 31 perturbed copies, each also turned by 180
degrees about the slice normal and the two image axes: 128 starts. Adam refines them
coarse to fine on the volume averaged over 2 x 2 x 2 blocks, keeping the best 16 after the
first level and the best 2 after the second; the highest-scoring of those and the
prediction is returned.
"""

import math

import torch
import torch.nn.functional as F

from geometry import Pose, pixel_lattice, quat_to_matrix, render_at_pose, so3_exp

POOL = 2                      # volume averaged over POOL^3 blocks, slices downsampled by POOL
BINS = 32                     # joint-histogram bins of the MI
NGF_WEIGHT = 2.0              # weight of NGF against MI
NGF_EPS = 0.1                 # NGF epsilon, as a fraction of each image's RMS gradient magnitude
PRIOR_WEIGHT = 0.02           # weight of the prior
PRIOR_SD = (10.0, 10.0)       # prior scale: degrees, voxels of the volume
TURN_COST = 0.02              # extra cost of a pose nearer a turn of the prediction than the prediction
STARTS = 32                   # the prediction and its perturbed copies
START_SD = (10.0, 10.0)       # perturbation SD: degrees, voxels of the volume
TURNS = ((1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0))   # 180 degrees about the normal, rows, columns
LEVELS = ((4, 40), (2, 40), (1, 40))   # (downsampling factor, Adam steps) per level
KEEP = (128, 16, 2)           # starts kept into each level
LR = (0.01, 0.01)             # Adam rates: quaternion, translation in half fields of view
CHUNK = 8                     # slices refined together


def _joint_histogram(a: torch.Tensor, b: torch.Tensor, bins: int) -> torch.Tensor:
    """Joint histogram of two ``[0, 1]`` images with linear Parzen windows.

    Args:
        a: ``(N, P)`` first image of each pair.
        b: ``(N, P)`` second image.
        bins: bins per axis.

    Returns:
        ``(N, bins, bins)`` tables, each summing to 1.
    """
    n = a.shape[0]
    xa, xb = a.clamp(0, 1) * (bins - 1), b.clamp(0, 1) * (bins - 1)
    ia, ib = xa.detach().floor().clamp(max=bins - 2).long(), xb.detach().floor().clamp(max=bins - 2).long()
    fa, fb = xa - ia, xb - ib
    base = (torch.arange(n, device=a.device) * bins * bins)[:, None]
    joint = torch.zeros(n * bins * bins, device=a.device, dtype=a.dtype)
    for da, wa in ((0, 1 - fa), (1, fa)):
        for db, wb in ((0, 1 - fb), (1, fb)):
            joint = joint.scatter_add(0, (base + (ia + da) * bins + ib + db).flatten(), (wa * wb).flatten())
    joint = joint.view(n, bins, bins)
    return joint / joint.sum((1, 2), keepdim=True).clamp_min(1e-8)


def mutual_information(fixed: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """MI of each image pair, from a `BINS`-bin joint histogram.

    Args:
        fixed: ``(N, 1, h, w)`` images in ``[0, 1]``.
        moving: ``(N, 1, h, w)`` images in ``[0, 1]``.

    Returns:
        ``(N,)`` MI in nats.
    """
    n = fixed.shape[0]
    joint = _joint_histogram(fixed.reshape(n, -1), moving.reshape(n, -1), BINS)
    entropy = lambda p, dims: -(p * p.clamp_min(1e-8).log()).sum(dims)
    return entropy(joint.sum(2), 1) + entropy(joint.sum(1), 1) - entropy(joint, (1, 2))


def _gradient(x: torch.Tensor) -> torch.Tensor:
    """Central differences ``(N, 2, h, w)``, border replicated."""
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return torch.cat([(p[..., 2:, 1:-1] - p[..., :-2, 1:-1]) / 2, (p[..., 1:-1, 2:] - p[..., 1:-1, :-2]) / 2], 1)


def normalised_gradient_fields(fixed: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """NGF of each image pair: the mean squared cosine between the two gradients.

    Args:
        fixed: ``(N, 1, h, w)`` images.
        moving: ``(N, 1, h, w)`` images.

    Returns:
        ``(N,)`` values in ``[0, 1]``.
    """
    def unit(g: torch.Tensor) -> torch.Tensor:
        mag2 = (g ** 2).sum(1, keepdim=True)
        eps = NGF_EPS * mag2.mean((2, 3), keepdim=True).sqrt()
        return g / (mag2 + eps ** 2).sqrt()
    cos2 = (unit(_gradient(fixed)) * unit(_gradient(moving))).sum(1, keepdim=True) ** 2
    return cos2.sum((1, 2, 3)) / cos2[0].numel()


def similarity(fixed: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """MI + `NGF_WEIGHT` x NGF of each image pair, ``(N,)``."""
    return mutual_information(fixed, moving) + NGF_WEIGHT * normalised_gradient_fields(fixed, moving)


def prior(R: torch.Tensor, t: torch.Tensor, R0: torch.Tensor, t0: torch.Tensor, t_sd: float) -> torch.Tensor:
    """Robust distance of each pose from the nearest of the prediction and its 3 turns.

    Args:
        R: ``(N, 3, 3)`` rotations.
        t: ``(N, 3)`` centres in voxels.
        R0: ``(N, 3, 3)`` predicted rotations.
        t0: ``(N, 3)`` predicted centres.
        t_sd: translation scale of the prior, in the voxels of ``t``.

    Returns:
        ``(N,)`` ``log(1 + d^2)``, plus ``TURN_COST / PRIOR_WEIGHT`` where a turn is nearest.
    """
    trace = torch.einsum("bij,bij->b", R, R0)
    turned = torch.zeros_like(trace, dtype=torch.bool)
    for signs in TURNS:
        trace_turn = torch.einsum("bij,bij->b", R, R0 * R0.new_tensor(signs))
        turned = turned | (trace_turn > trace)
        trace = torch.maximum(trace, trace_turn)
    angle2 = (3 - trace) * (180 / math.pi) ** 2          # squared angle in degrees^2, smooth at 0
    d2 = angle2 / PRIOR_SD[0] ** 2 + ((t - t0) ** 2).sum(1) / t_sd ** 2
    return torch.log1p(d2) + turned.float() * TURN_COST / PRIOR_WEIGHT


def start_poses(pose: Pose, seeds: list[int], t_sd: float) -> Pose:
    """The prediction and its perturbed copies, each also under the 3 turns.

    Args:
        pose: ``N`` predicted poses.
        seeds: one seed per slice for its perturbations.
        t_sd: translation SD of the perturbations, in the voxels of ``pose.t``; rotation SD is `START_SD`.

    Returns:
        ``N * STARTS * 4`` poses, slice-major.
    """
    n, k = pose.R.shape[0], STARTS
    turns, shifts = [], []
    for seed in seeds:
        g = torch.Generator().manual_seed(int(seed))
        turns.append(so3_exp(torch.randn(k - 1, 3, generator=g) * torch.deg2rad(torch.full((k - 1, 1), START_SD[0]))))
        shifts.append(torch.randn(k - 1, 3, generator=g) * torch.full((k - 1, 1), t_sd))
    turn = torch.cat([torch.eye(3).expand(n, 1, 3, 3), torch.stack(turns)], 1)
    shift = torch.cat([torch.zeros(n, 1, 3), torch.stack(shifts)], 1)
    R = turn.to(pose.R.device) @ pose.R[:, None]
    R = torch.cat([R] + [R @ torch.diag(torch.tensor(signs)).to(R.device) for signs in TURNS], 1)
    shift = torch.cat([shift] * (1 + len(TURNS)), 1).to(pose.t.device)
    k = R.shape[1]
    return Pose(R.flatten(0, 1), (pose.t[:, None] + shift).flatten(0, 1), pose.s.repeat_interleave(k))


def _refine_chunk(pose: Pose, seeds: list[int], patch: torch.Tensor, volume: torch.Tensor, voxel: float) -> Pose:
    """Refine a few slices: multi-start Adam over the pyramid, then the final pick.

    Args:
        pose: ``B`` start poses in ``volume``'s voxels.
        seeds: one seed per slice.
        patch: ``(B, 1, H, W)`` slices.
        volume: ``(D, H, W)`` volume.
        voxel: size of a ``volume`` voxel in voxels of the original volume.

    Returns:
        ``B`` refined poses.
    """
    device = volume.device
    B, _, H, W = patch.shape
    t_sd = PRIOR_SD[1] / voxel
    cur = start_poses(pose, seeds, START_SD[1] / voxel)
    total = cur.R.shape[0] // B
    score_last = None
    for level, (factor, steps) in enumerate(LEVELS):
        if KEEP[level] < total and score_last is not None:
            k_now = cur.R.shape[0] // B
            top = score_last.view(B, k_now).topk(KEEP[level], dim=1).indices
            pick = (top + torch.arange(B, device=device)[:, None] * k_now).flatten()
            cur = Pose(cur.R[pick], cur.t[pick], cur.s[pick])
        k_now = cur.R.shape[0] // B
        sec = torch.arange(B, device=device).repeat_interleave(k_now)
        h, w = H // factor, W // factor
        lattice = pixel_lattice(h, w, device)
        fixed = F.interpolate(patch[sec], size=(h, w), mode="area") if factor > 1 else patch[sec]
        R0, t0 = pose.R[sec], pose.t[sec]
        q = torch.zeros(cur.R.shape[0], 4, device=device)
        q[:, 0] = 1
        q.requires_grad_(True)
        dt = torch.zeros(cur.R.shape[0], 3, device=device, requires_grad=True)
        half_fov = (0.5 * H * cur.s).view(-1, 1)
        base = cur

        def live() -> tuple[torch.Tensor, torch.Tensor]:
            return quat_to_matrix(q) @ base.R, base.t + dt * half_fov

        opt = torch.optim.Adam([{"params": [q], "lr": LR[0]}, {"params": [dt], "lr": LR[1]}])
        best_val = torch.full((cur.R.shape[0],), float("-inf"), device=device)
        best_q, best_dt = q.detach().clone(), dt.detach().clone()
        with torch.enable_grad():
            for _ in range(steps):
                R, t = live()
                moving = render_at_pose(volume, Pose(R, t, cur.s * factor), lattice)
                val = similarity(fixed, moving) - PRIOR_WEIGHT * prior(R, t, R0, t0, t_sd)
                with torch.no_grad():
                    better = val.detach() > best_val
                    best_val = torch.where(better, val.detach(), best_val)
                    best_q[better], best_dt[better] = q.detach()[better], dt.detach()[better]
                opt.zero_grad()
                (-val.sum()).backward()
                opt.step()
        with torch.no_grad():
            q.copy_(best_q)
            dt.copy_(best_dt)
            R, t = live()
            cur = Pose(R.detach(), t.detach(), cur.s)
            score_last = best_val
    # The final pick per slice, among the prediction and the survivors, at full resolution.
    with torch.no_grad():
        k_now = cur.R.shape[0] // B
        cand = Pose(torch.cat([pose.R, cur.R]), torch.cat([pose.t, cur.t]), torch.cat([pose.s, cur.s]))
        sec = torch.cat([torch.arange(B, device=device), torch.arange(B, device=device).repeat_interleave(k_now)])
        moving = render_at_pose(volume, cand, pixel_lattice(H, W, device))
        val = similarity(patch[sec], moving) - PRIOR_WEIGHT * prior(cand.R, cand.t, pose.R[sec], pose.t[sec], t_sd)
        table = torch.cat([val[:B, None], val[B:].view(B, k_now)], 1)
        pick = table.argmax(1)
        idx = torch.where(pick == 0, torch.arange(B, device=device),
                          B + torch.arange(B, device=device) * k_now + pick - 1)
        return Pose(cand.R[idx], cand.t[idx], cand.s[idx])


@torch.no_grad()
def refine(volume: torch.Tensor, slices: torch.Tensor, pose: Pose, seeds: list[int] | None = None) -> Pose:
    """Refine predicted slice poses by multi-start registration to the volume.

    Args:
        volume: ``(D, H, W)`` volume in ``[0, 1]``, on the device to run on.
        slices: ``(N, 1, S, S)`` slices in ``[0, 1]``, as the network saw them.
        pose: ``N`` predicted poses in voxels; ``pose.s`` is the slices' voxels per pixel.
        seeds: seed of each slice's random starts; ``0 .. N - 1`` by default.

    Returns:
        ``N`` refined poses on the CPU, the scale unchanged.
    """
    device = volume.device
    seeds = list(range(len(pose.R))) if seeds is None else list(seeds)
    pooled = F.avg_pool3d(volume[None, None], POOL)[0, 0]
    small = F.interpolate(slices, scale_factor=1 / POOL, mode="area")
    # In the pooled volume's voxels; the downsampled slices keep their voxels per pixel.
    start = Pose(pose.R, (pose.t - (POOL - 1) / 2) / POOL, pose.s)
    rotations, centres = [], []
    for b in range(0, len(seeds), CHUNK):
        sl = slice(b, b + CHUNK)
        out = _refine_chunk(Pose(start.R[sl].to(device), start.t[sl].to(device), start.s[sl].to(device)),
                            seeds[sl], small[sl].to(device), pooled, POOL)
        rotations.append(out.R.cpu())
        centres.append(out.t.cpu() * POOL + (POOL - 1) / 2)
    return Pose(torch.cat(rotations), torch.cat(centres), pose.s.cpu())
