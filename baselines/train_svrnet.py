"""Train SVRnet (Hou et al., 2018) on simulated slices of a run's volume.

    python baselines/train_svrnet.py --run runs/case1 --fov 115

A port of the authors' train_svrnet.py with the anchor-point loss: Inception v3 from a random
start, Adam at a constant 1e-4, 200 000 iterations at batch 36. Their offline slices are
replaced by the run's sampler, on the fly, at one field of view: as published with no
augmentation, or with --augment as train.py's. Every 5000 steps the network is scored on clean
simulated slices. Writes model.pt and log.jsonl to <run>/svrnet/.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from augment import GROUPS
from common import run_sampler
from geometry import normalised_to_voxel, pixel_lattice
from loader import SliceLoader
from loss import pose_metrics
from sampler import SamplerConfig
from svrnet import SVRNet, ap_loss

ITERATIONS = 200_000   # their --train_iter
LR = 1e-4              # their --init_lr, constant
BATCH_SIZE = 36        # their --batch_size
SAVE_STEPS = 1000      # their --ckpt_steps; also the batches of one loader pass
LOG_STEPS = 10         # their --log_steps
PATCH = 256            # the side of our slices
SEED = 0
VAL_STEPS = 5000       # steps between scores on clean slices
VAL_BATCHES = 8
VAL_SEED = 4242
SOURCE = "github.com/farrell236/SVRnet at ff9d3ab87be915631f5ab3690f9b7902cb711fe6"


@torch.no_grad()
def validate(net: SVRNet, volume: torch.Tensor, cfg: SamplerConfig, device: str) -> dict[str, float]:
    """Median rotation (degrees) and centre (voxels) errors on a fixed draw of clean simulated slices."""
    net.eval()
    lattice, held = pixel_lattice(PATCH, PATCH, device), []
    for slices, pose in SliceLoader(volume, cfg, BATCH_SIZE, VAL_BATCHES, augment=(), device=device, seed=VAL_SEED):
        R, t_norm = net(slices, pose.s.log())
        t_vox = normalised_to_voxel(t_norm.view(-1, 3, 1, 1), tuple(volume.shape)).view(-1, 3)
        held.append(pose_metrics(R, t_vox, pose, lattice))
    net.train()
    return {k: float(torch.cat([h[k] for h in held]).median()) for k in ("drot_deg", "dt_vox")}


def main(argv: list[str] | None = None) -> None:
    """Train, score on a stride, and write the checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder written by scripts/train.py")
    parser.add_argument("--fov", type=float, required=True, help="side of the slices in mm, as predict.py reads them")
    parser.add_argument("--augment", default="none", help=f"augmentation groups: {', '.join(GROUPS)}, or none "
                        "(default: none, as published)")
    parser.add_argument("--iterations", type=int, default=ITERATIONS, help="training steps (default: 200000)")
    parser.add_argument("--centre", action=argparse.BooleanOptionalAction, default=True,
                        help="centre each slice on its tissue before the network (default: on)")
    parser.add_argument("--out", help="output folder (default: <run>/svrnet)")
    parser.add_argument("--resume", action="store_true", help="continue from the output folder's resume.pt")
    args = parser.parse_args(argv)
    augment = () if args.augment == "none" else tuple(a.strip() for a in args.augment.split(","))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out) if args.out else Path(args.run) / "svrnet"
    out.mkdir(parents=True, exist_ok=True)

    cfg, volume, mask = run_sampler(args.run, args.fov)
    torch.manual_seed(SEED)                     # dropout and CLAHE draw from the global generator
    net = SVRNet(tuple(volume.shape), cfg.scale_range[0], PATCH, args.centre).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR, betas=(0.9, 0.999), eps=1e-8)   # TF 1.13's defaults
    loader = SliceLoader(volume, cfg, BATCH_SIZE, SAVE_STEPS, mask=mask, augment=augment, device=device, seed=SEED)
    step = 0
    if args.resume:
        state = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        loader.generator.set_state(state["generator"])
        loader.aug_generator.set_state(state["aug_generator"])
        torch.random.set_rng_state(state["rng"])
        step = state["step"]
        print(f"resumed at step {step}")

    def checkpoint() -> dict:
        return {"state_dict": net.state_dict(), "volume_shape": net.volume_shape, "scale": net.scale,
                "patch": net.patch, "centre": net.centre, "tissue_threshold": net.tissue_threshold, "step": step,
                "augment": list(augment), "fov_mm": args.fov, "source": SOURCE}

    print(f"SVRnet: {args.iterations} steps of {BATCH_SIZE} slices, {args.fov:g} mm across, "
          f"augmentation {', '.join(augment) or 'none'}", flush=True)
    with open(out / "log.jsonl", "a") as log:
        start = time.time()
        while step < args.iterations:
            for slices, pose in loader:
                with torch.no_grad():
                    images, shift = net.prepare(slices, pose.s.log())
                    target = net.targets(pose, shift)
                loss = ap_loss(net.anchors(images), target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step += 1
                if step % LOG_STEPS == 0:
                    print(f"step {step}, loss {loss.item():.5f}, "
                          f"{BATCH_SIZE * LOG_STEPS / (time.time() - start):.1f} slices/s", flush=True)
                    log.write(json.dumps({"step": step, "loss": loss.item()}) + "\n")
                    start = time.time()
                if step % VAL_STEPS == 0 or step == args.iterations:
                    scores = validate(net, volume, cfg, device)
                    print(f"    clean slices: rotation {scores['drot_deg']:.1f} deg, centre {scores['dt_vox']:.1f} vox",
                          flush=True)
                    log.write(json.dumps({"step": step, "val": scores}) + "\n")
                    log.flush()
                if step == args.iterations:
                    break
            torch.save({**checkpoint(), "optimizer": optimizer.state_dict(), "generator": loader.generator.get_state(),
                        "aug_generator": loader.aug_generator.get_state(), "rng": torch.random.get_rng_state()},
                       out / "resume.pt")
    torch.save(checkpoint(), out / "model.pt")
    print(f"done: {out / 'model.pt'}")


if __name__ == "__main__":
    main()
