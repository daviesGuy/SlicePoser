"""SVRnet (Hou et al., 2018): place slices with a network trained by train_svrnet.py.

    python baselines/run_svrnet.py --run runs/case1 --pixel-size 0.1 slices/*.png

A port of the anchor-point branch of the authors' evaluate_ifind.py: dropout off, and each
slice given the scale it was read at. Writes poses.csv to <run>/svrnet/, as predict.py does.
"""

import argparse
import time
from pathlib import Path

import torch

from common import add_slice_arguments, read_slices, write_results
from geometry import Pose
from model import predict_pose
from svrnet import SVRNet, load_svrnet

BATCH_SIZE = 36   # slices per forward pass, their training batch


def place(net: SVRNet, slices: torch.Tensor, scale: float, device: str) -> Pose:
    """The poses of ``(N, 1, 256, 256)`` slices read at ``scale`` voxels per pixel, on the CPU."""
    pose = predict_pose(net, torch.nn.Identity(), slices.to(device), net.volume_shape, scale, batch_size=BATCH_SIZE)
    return pose.to("cpu")


def main(argv: list[str] | None = None) -> None:
    """Read the slices, place them, write poses.csv."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_slice_arguments(parser)
    parser.add_argument("--ckpt", help="checkpoint from train_svrnet.py (default: <run>/svrnet/model.pt)")
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, _ = load_svrnet(args.ckpt or Path(args.run) / "svrnet" / "model.pt", device)
    volume, slices, scale, infos, image = read_slices(args)
    if tuple(volume.shape) != net.volume_shape:
        raise SystemExit(f"the network was trained on a {net.volume_shape} volume, the run's is {tuple(volume.shape)}")
    start = time.time()
    pose = place(net, slices, scale, device)
    path = write_results(args, "svrnet", infos, pose, image)
    print(f"{len(infos)} slices, {(time.time() - start) / len(infos) * 1e3:.0f} ms each; wrote {path}")


if __name__ == "__main__":
    main()
