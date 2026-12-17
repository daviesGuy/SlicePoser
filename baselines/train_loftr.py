"""Fine-tune LoFTR-S2V (Frolov et al., 2025) on simulated slices of a run's volume, from their released weights.

    python baselines/train_loftr.py --run runs/case1 --fov 115 --augment intensity,geometric,destructive

Their training step, unchanged: coarse supervision, matcher, fine supervision and loss
(``PL_LoFTRS2V._trainval_inference``), with the exact unfold of `loftr_fast`. Their recipe:
AdamW at decay 0.1, clipping at 0.5, and the rate LoFTR's rule gives a batch of 24, their 24
GPUs at batch 1. Here the 24 slices pass one at a time and their gradients add up, which is the
mean the 24 GPUs took. The 24 slices share one cube, so the 3-D backbone runs once for the 24
(`group_step`): the gradients do not change, and its batch norm updates once a step, as on each
of their GPUs. Their schedule, a linear warm-up and x0.5 at epochs 3, 6, 9 and 12 of 14, is
fitted to the run's length. The slices come from the run's sampler at one field of view, with
no augmentation, or with --augment as train.py's. Every 500 steps the network is scored on clean
simulated slices, placed with no refinement. Writes model.ckpt, in their format, and log.jsonl
to <run>/loftr/; run_loftr.py --ckpt reads it.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import nh_upstream  # noqa: F401  -- before any import of their packages
import loftr_fast
from augment import GROUPS
from common import run_sampler
from geometry import Pose, pixel_lattice, pose_error, pose_rms
from loader import SliceLoader
from nh_bridge import MATCHER_ORIGIN, nh_scale, nh_to_pose, patch_to_slice, pose_to_nh, volume_to_cube
from nh_rs2v_baseline.lightning.model import PL_LoFTRS2V, build_optimizer
from nh_rs2v_baseline.nn.config.default_s2v import get_cfg_defaults
from run_loftr import CKPT, place
from run_optim import PATCH, SIZE

SAMPLES = 300_000          # slices to train on: 12 500 steps of 24
TRUE_BATCH = 24            # their 24 GPUs at batch 1 (supplement §2.2); the slices of one step
WARMUP = 12_800 / 87_444   # their warm-up of the run: 4800 steps / (24 / 64) by LoFTR's rule, of 14 epochs x 6246 steps
MILESTONES = (3 / 14, 6 / 14, 9 / 14, 12 / 14)   # their x0.5 at epochs 3, 6, 9 and 12 of 14
GAMMA = 0.5                # their MSLR_GAMMA
CLIP = 0.5                 # their GRADIENT_CLIPPING, on the gradient norm, as Lightning clips
CKPT_STEPS = 250           # steps between resume.pt writes; also the batches of one loader pass
LOG_STEPS = 10
VAL_STEPS = 500            # steps between validation passes
VAL_DRAWS = 16             # clean draws in the in-domain tab
VAL_SEED = 4242
SEED = 0
SOURCE = "github.com/xaf-cv/NH-RS2V-baselines at 3f33ffa13c7372532e8cf48f5a9085c7d8aa8a58, weights wacv_2025.ckpt"


def learning_rate(step: int, steps: int, peak: float) -> float:
    """Their schedule fitted to the run: linear warm-up from 0, then x`GAMMA` at each milestone.

    Args:
        step: optimiser steps done.
        steps: optimiser steps in the run.
        peak: the rate after the warm-up.

    Returns:
        The rate of the next step.
    """
    warm = min(1.0, step / (WARMUP * steps))
    return peak * warm * GAMMA ** sum(step >= round(milestone * steps) for milestone in MILESTONES)


def scaling(cube: torch.Tensor) -> tuple[float, float]:
    """Their input scaling, ``zero_mean_scale``: subtract the cube's mean, divide by 3 of its SDs.

    Args:
        cube: the ``(SIZE, SIZE, SIZE)`` cube.

    Returns:
        ``(mean, divisor)``.
    """
    cube_np = cube.cpu().numpy()
    return float(np.nanmean(cube_np)), 3.0 * float(np.nanstd(cube_np))


def group_step(model: PL_LoFTRS2V, cube_n: torch.Tensor, slices: torch.Tensor, A: torch.Tensor) -> dict:
    """Add one step's gradients: each slice against the one cube, the 3-D backbone run once.

    Args:
        model: their module, in train mode.
        cube_n: ``(1, 1, SIZE, SIZE, SIZE)`` scaled cube.
        slices: ``(B, 1, SIZE, SIZE)`` scaled slices.
        A: ``(B, 4, 4)`` true slice-to-cube maps in the network's frame.

    Returns:
        Their loss scalars, the mean over the slices, on the device.
    """
    backbone = model.matcher.backbone_3d
    features = backbone(cube_n)
    leaves = [feature.detach().requires_grad_() for feature in features]
    backbone.forward = lambda volume: leaves      # the matcher's call returns the leaves, for this step only
    sums: dict = {}
    try:
        for i in range(slices.shape[0]):
            batch = {"problem_id": "draw", "slice": slices[i:i + 1], "volume": cube_n, "A_gt": A[i:i + 1]}
            model._trainval_inference(batch)
            (batch["loss"] / slices.shape[0]).backward()
            for key, value in batch["loss_scalars"].items():
                sums[key] = sums.get(key, 0.0) + value / slices.shape[0]
    finally:
        del backbone.forward                      # the class's forward again
    torch.autograd.backward(features, [leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)
                                       for leaf in leaves])
    return sums


def validate(model: PL_LoFTRS2V, tabs: dict, cube: np.ndarray, frame, step: int, log) -> None:
    """Place every slice of each tab with their network and robust fit, no refinement; print and log the scores.

    Args:
        model: their module; left in train mode, the RNG state as it was.
        tabs: tag to ``(slices, S, truth)``: ``(N, SIZE, SIZE)`` slices, ``(N, 2)`` given scales, true poses.
        cube: the unscaled cube, as `run_loftr.place` takes it.
        frame: the cube's `CubeFrame`.
        step: optimiser steps done.
        log: the open ``log.jsonl``.
    """
    rng_cpu, rng_cuda = torch.random.get_rng_state(), torch.cuda.get_rng_state_all()
    model.eval()
    lattice = pixel_lattice(PATCH, PATCH, torch.device("cpu"))
    scores = {}
    for tag, (slices, S, truth) in tabs.items():
        poses = []
        for i in range(len(slices)):
            R, T, origin, _ = place(model, slices[i], cube, S[i], lo=False)
            poses.append(nh_to_pose(torch.from_numpy(R).float()[None], torch.from_numpy(T).float()[None],
                                    torch.from_numpy(S[i:i + 1]).float(), frame, PATCH, origin))
        pred = Pose(R=torch.cat([p.R for p in poses]), t=torch.cat([p.t for p in poses]),
                    s=torch.cat([p.s for p in poses]))
        drot = pose_error(pred, truth)[0]
        scores[tag] = {"drot_deg": float(drot.median()), "rms_vox": float(pose_rms(pred, truth, lattice).median()),
                       "within_5deg": float((drot < 5).float().mean())}
    model.train()
    torch.random.set_rng_state(rng_cpu)
    torch.cuda.set_rng_state_all(rng_cuda)
    print(f"    val at step {step}  " + "   ".join(
        f"{tag}: rms {m['rms_vox']:6.1f}vox rot {m['drot_deg']:5.1f}deg {m['within_5deg']:.0%} within 5deg"
        for tag, m in scores.items()), flush=True)
    log.write(json.dumps({"step": step, "val": scores}) + "\n")
    log.flush()


def tab(slices: torch.Tensor, truth: Pose, frame) -> tuple:
    """One validation tab in the form `run_loftr.place` takes.

    Args:
        slices: ``(N, 1, PATCH, PATCH)`` slices.
        truth: their true poses.
        frame: the cube's `CubeFrame`.

    Returns:
        ``(slices, S, truth)``: numpy slices and scales, and the poses on the CPU.
    """
    truth = truth.to("cpu")
    S = nh_scale(truth.s, frame, PATCH)
    return patch_to_slice(slices.cpu(), SIZE)[:, 0].numpy(), S.double().numpy(), truth


def main(argv: list[str] | None = None) -> None:
    """Fine-tune, score on a stride, and write the checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder written by scripts/train.py")
    parser.add_argument("--fov", type=float, required=True, help="side of the slices in mm, as predict.py reads them")
    parser.add_argument("--augment", default="none", help=f"augmentation groups: {', '.join(GROUPS)}, or none "
                        "(default: none)")
    parser.add_argument("--samples", type=int, default=SAMPLES, help="slices to train on (default: 300000)")
    parser.add_argument("--out", help="output folder (default: <run>/loftr)")
    parser.add_argument("--resume", action="store_true", help="continue from the output folder's resume.pt")
    args = parser.parse_args(argv)
    augment = () if args.augment == "none" else tuple(a.strip() for a in args.augment.split(","))
    if not torch.cuda.is_available():
        raise SystemExit("fine-tuning LoFTR-S2V needs a GPU")
    device = "cuda"
    out = Path(args.out) if args.out else Path(args.run) / "loftr"
    out.mkdir(parents=True, exist_ok=True)
    loftr_fast.install()

    cfg, volume, mask = run_sampler(args.run, args.fov)
    torch.manual_seed(SEED)                         # their coarse matching and CLAHE draw from the global generator
    loader = SliceLoader(volume, cfg, TRUE_BATCH, CKPT_STEPS, mask=mask, augment=augment, device=device, seed=SEED)
    cube, frame = volume_to_cube(loader.volume.cpu(), SIZE)
    mean, divisor = scaling(cube)
    cube_n = ((cube - mean) / divisor)[None, None].to(device)
    # Drawn before any resumed state is restored, so every run scores the same slices.
    slices, truth = SliceLoader(volume, cfg, VAL_DRAWS, 1, augment=(), device=device, seed=VAL_SEED).batch()
    tabs = {"clean": tab(slices, truth, frame)}

    config = get_cfg_defaults()
    config.TRAINER.TRUE_LR = config.TRAINER.CANONICAL_LR * TRUE_BATCH / config.TRAINER.CANONICAL_BS
    model = PL_LoFTRS2V(config=config, size=SIZE, pretrained_weights=CKPT).train().to(device)
    optimizer = build_optimizer(model, config)
    steps = args.samples // TRUE_BATCH
    step = 0
    if args.resume:
        state = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
        model.matcher.load_state_dict({k.removeprefix("matcher."): v for k, v in state["state_dict"].items()})
        optimizer.load_state_dict(state["optimizer"])
        loader.generator.set_state(state["generator"])
        loader.aug_generator.set_state(state["aug_generator"])
        torch.random.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state_all(state["rng_cuda"])
        step = state["step"]
        print(f"resumed at step {step}")

    def checkpoint() -> dict:
        return {"state_dict": {f"matcher.{key}": value for key, value in model.matcher.state_dict().items()},
                "step": step, "steps": steps, "augment": list(augment), "fov_mm": args.fov, "source": SOURCE}

    print(f"LoFTR-S2V: {steps} steps of {TRUE_BATCH} slices, peak rate {config.TRAINER.TRUE_LR:g}, "
          f"{args.fov:g} mm across, augmentation {', '.join(augment) or 'none'}", flush=True)
    with open(out / "log.jsonl", "a") as log:
        if step == 0:
            validate(model, tabs, cube.numpy(), frame, step, log)   # the released weights
        start = time.time()
        while step < steps:
            for slices, pose in loader:
                theirs = (patch_to_slice(slices, SIZE) - mean) / divisor
                _, _, _, A = pose_to_nh(pose, frame, PATCH, MATCHER_ORIGIN)   # their supervision's frame
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(step, steps, config.TRAINER.TRUE_LR)
                scalars = group_step(model, cube_n, theirs, A.to(device))
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % LOG_STEPS == 0:
                    row = {"step": step, "lr": optimizer.param_groups[0]["lr"], "grad_norm": float(grad_norm),
                           **{key: float(value) for key, value in scalars.items()}}
                    rate = TRUE_BATCH * LOG_STEPS / (time.time() - start)
                    print(f"step {step}: loss {row['loss']:.4f} (coarse {row['loss_c']:.4f}, fine "
                          f"{row['loss_f']:.4f}), lr {row['lr']:.2e}, grad {row['grad_norm']:.2f}, "
                          f"{rate:.1f} slices/s", flush=True)
                    log.write(json.dumps(row) + "\n")
                    start = time.time()
                if step % VAL_STEPS == 0 or step == steps:
                    validate(model, tabs, cube.numpy(), frame, step, log)
                    start = time.time()
                if step == steps:
                    break
            torch.save({**checkpoint(), "optimizer": optimizer.state_dict(), "generator": loader.generator.get_state(),
                        "aug_generator": loader.aug_generator.get_state(), "rng_cpu": torch.random.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all()}, out / "resume.pt")
    torch.save(checkpoint(), out / "model.ckpt")
    print(f"done: {out / 'model.ckpt'}")


if __name__ == "__main__":
    main()
