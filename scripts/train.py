"""Train a pose network on simulated slices of one volume.

    python scripts/train.py --volume t2.nii.gz --mask brain.nii.gz --out runs/case1

The run folder receives the prepared volume and mask (volume.nii.gz, mask.nii.gz), check.png
(three planes through the volume with the tissue outline), train.log, and model.pt, written
every 50 epochs and at the end. --resume continues a run from its folder.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import nibabel as nib
import torch

from augment import GROUPS
from features import FEATURES, build_features
from geometry import Pose, normalised_to_voxel, pixel_lattice
from loader import SliceLoader
from loss import lever_arm, pose_loss, pose_metrics
from model import PoseRegressor, save_model
from prepare import load_volume, prepare_volume, save_prepared
from sampler import PLANES, SIZE, SamplerConfig

STEPS_PER_EPOCH = 100
WARMUP = 500           # steps of linear warm-up before the cosine decay
SAVE_EVERY = 50        # epochs between writes of model.pt, each with a validation
VAL_BATCHES = 8        # batches of clean simulated slices per validation
VAL_SEED = 4242
CROP_PAD = 2           # voxels kept around the tissue when the volume is cropped


def numbers(spec: str, counts: tuple[int, ...], flag: str) -> list[float]:
    """Comma-separated numbers, as many as one of ``counts``."""
    try:
        values = [float(v) for v in spec.split(",")]
    except ValueError:
        values = []
    if len(values) not in counts:
        raise SystemExit(f"{flag}: expected {' or '.join(map(str, counts))} comma-separated numbers, got {spec!r}")
    return values


def parse_args() -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--volume", help="the 3-D volume, NIfTI")
    parser.add_argument("--mask", help="tissue mask, NIfTI on any grid (default: an Otsu threshold of the volume)")
    parser.add_argument("--out", required=True, help="run folder")
    parser.add_argument("--voxel-size", type=float, help="average the volume down to this voxel size in mm, "
                        "a multiple of its own (default: keep it)")
    parser.add_argument("--features", choices=FEATURES, default="anatomix", help="network input (default: anatomix)")
    parser.add_argument("--anatomix-weights", help="local anatomix weights (default: download them)")
    parser.add_argument("--plane", choices=tuple(PLANES), help="centre the orientations on this plane of the volume "
                        "(default: none)")
    parser.add_argument("--angle-range", default="180", help="half-width in degrees of the orientations about "
                        "--plane: one number, or three for the in-plane turn and the two tilts (default: 180)")
    parser.add_argument("--center-margin", default="0.2", help="fraction of each axis kept clear of slice centres, "
                        "one number or one per axis (default: 0.2)")
    parser.add_argument("--fov-range", help="side of a simulated slice in mm, min,max (default: 128 to 512 voxels; "
                        "slices are 256 pixels)")
    parser.add_argument("--augment", default=",".join(GROUPS), help=f"augmentation groups: {', '.join(GROUPS)}, "
                        "or none (default: all three)")
    parser.add_argument("--epochs", type=int, default=5000, help=f"epochs of {STEPS_PER_EPOCH} steps (default: 5000)")
    parser.add_argument("--batch-size", type=int, default=32, help="slices per step (default: 32)")
    parser.add_argument("--lr", type=float, default=3e-4, help="peak learning rate (default: 3e-4)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--resume", action="store_true", help="continue the run in --out")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    return parser.parse_args()


def new_run(args: argparse.Namespace, out: Path, log) -> dict:
    """Prepare the volume into the run folder; return the run's config."""
    if args.volume is None:
        raise SystemExit("--volume is required for a new run")
    augment = () if args.augment == "none" else tuple(a.strip() for a in args.augment.split(","))
    if set(augment) - set(GROUPS):
        raise SystemExit(f"--augment: choose from {', '.join(GROUPS)}, or none")
    angles = numbers(args.angle_range, (1, 3), "--angle-range")
    margin = numbers(args.center_margin, (1, 3), "--center-margin")
    image = nib.load(args.volume)
    volume, mask, affine, report = prepare_volume(image, nib.load(args.mask) if args.mask else None,
                                                  spacing_mm=args.voxel_size, crop_pad=CROP_PAD)
    save_prepared(out, volume, mask, affine)
    zooms = [round(float(z), 4) for z in image.header.get_zooms()[:3]]
    log(f"volume  {args.volume}: {list(image.shape[:3])} at {zooms} mm -> {list(volume.shape)} "
        f"at {report['zooms_mm'][0]:g} mm, RAS")
    parts = report["mask"]["components_before"]
    log(f"mask    {args.mask or 'Otsu threshold'}: {report['mask']['volume_ml']:.0f} ml"
        + (f", the largest of {parts} parts" if parts > 1 else ""))
    voxel_mm = report["zooms_mm"][0]
    fov = numbers(args.fov_range, (2,), "--fov-range") if args.fov_range else [128 * voxel_mm, 512 * voxel_mm]
    log(f"slices  {fov[0]:g} to {fov[1]:g} mm across")
    return {
        "features": args.features,
        "volume_shape": list(volume.shape),
        "sampler": {"angle_center": list(PLANES[args.plane]) if args.plane else [0.0, 0.0, 0.0],
                    "angle_range": angles * 3 if len(angles) == 1 else angles,
                    "scale_range": [fov[0] / (voxel_mm * SIZE), fov[1] / (voxel_mm * SIZE)],
                    "center_margin": margin * 3 if len(margin) == 1 else margin},
        "augment": list(augment),
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed, "epoch": 0,
    }


def schedule(step: int, total: int) -> float:
    """The learning-rate factor of a step: linear warm-up, then cosine decay to 0."""
    if step < WARMUP:
        return (step + 1) / WARMUP
    return 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(total - WARMUP, 1)))


def errors(held: list[tuple[torch.Tensor, torch.Tensor, Pose]], shape: tuple[int, int, int],
           lattice: torch.Tensor) -> dict[str, float]:
    """Median rotation (degrees), centre (voxels) and RMS pixel (voxels) errors of held network outputs."""
    m = torch.cat([h[0] for h in held])
    t_vox = normalised_to_voxel(torch.cat([h[1] for h in held]).view(-1, 3, 1, 1), shape).view(-1, 3)
    pose = Pose(*(torch.cat([getattr(h[2], f) for h in held]) for f in "Rts"))
    return {k: float(v.median()) for k, v in pose_metrics(m, t_vox, pose, lattice).items()}


def main() -> None:
    """Prepare the run, then train, validate and save."""
    args = parse_args()
    out = Path(args.out)
    if not args.resume and (out / "model.pt").exists():
        raise SystemExit(f"{out} already holds a run; pass --resume to continue it, or choose another --out")
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "train.log", "a")

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    log(" ".join(sys.argv))
    if args.resume:
        ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
        config = ckpt["config"]
    else:
        config = new_run(args, out, log)
    log("config  " + json.dumps({k: v for k, v in config.items() if k != "epoch"}))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fast = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    torch.manual_seed(config["seed"])
    volume, mask = load_volume(out / "volume.nii.gz"), load_volume(out / "mask.nii.gz")
    shape = tuple(volume.shape)
    cfg = SamplerConfig(**config["sampler"])
    features, channels = build_features(config["features"], device, args.anatomix_weights)
    net = PoseRegressor(channels, pretrained=not args.resume).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    total = config["epochs"] * STEPS_PER_EPOCH
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: schedule(step, total))
    start = config["epoch"]
    if args.resume:
        net.load_state_dict(ckpt["state_dict"])
        state = torch.load(out / "resume.pt", map_location=device, weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        log(f"resumed at epoch {start}")
    loader = SliceLoader(volume, cfg, config["batch_size"], STEPS_PER_EPOCH, mask=mask,
                         augment=tuple(config["augment"]), device=device, seed=config["seed"] + start)
    validation = list(SliceLoader(volume, cfg, config["batch_size"], VAL_BATCHES, augment=(), device=device,
                                  seed=VAL_SEED))
    lattice, lever = pixel_lattice(SIZE, SIZE, device), lever_arm(SIZE, SIZE)
    if fast:
        net.compile()
        if config["features"] == "anatomix":
            features.unet.compile()
    log(f"device  {device}, {'bf16, compiled' if fast else 'fp32'}; epochs {start + 1} to {config['epochs']}")
    if args.wandb:
        import wandb
        wandb.init(project="sliceposer", name=out.name, config=config, resume="allow")

    for epoch in range(start, config["epochs"]):
        net.train()
        tic, loss_sum, held = time.time(), 0.0, []
        for slices, pose in loader:
            with torch.autocast(device, dtype=torch.bfloat16, enabled=fast):
                m, t_norm = net(features(slices), pose.s.log())
            m, t_norm = m.float(), t_norm.float()
            loss, _ = pose_loss(m, normalised_to_voxel(t_norm.view(-1, 3, 1, 1), shape).view(-1, 3), pose, lever)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum = loss_sum + loss.detach()
            held.append((m.detach(), t_norm.detach(), pose))
        train = errors(held, shape, lattice)
        row = {"epoch": epoch + 1, "loss": float(loss_sum) / len(loader), **{f"train_{k}": v for k, v in train.items()}}
        line = (f"epoch {epoch + 1}/{config['epochs']}  loss {row['loss']:.4f}  rotation {train['drot_deg']:.1f} deg  "
                f"centre {train['dt_vox']:.1f} vox  {time.time() - tic:.1f} s")
        if (epoch + 1) % SAVE_EVERY == 0 or epoch + 1 == config["epochs"]:
            net.eval()
            with torch.no_grad():
                val = errors([(*net(features(s), p.s.log()), p) for s, p in validation], shape, lattice)
            row.update({f"val_{k}": v for k, v in val.items()})
            line += f"  | clean slices: rotation {val['drot_deg']:.1f} deg, centre {val['dt_vox']:.1f} vox"
            config["epoch"] = epoch + 1
            save_model(out / "model.pt", net, config)
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, out / "resume.pt")
        log(line)
        if args.wandb:
            wandb.log(row)
    log(f"done: {out / 'model.pt'}")


if __name__ == "__main__":
    main()
