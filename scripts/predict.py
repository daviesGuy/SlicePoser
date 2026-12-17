"""Place 2-D slices in the volume of a trained run.

    python scripts/predict.py --run runs/case1 --pixel-size 0.1 slices/*.png

Each image's tissue is found and resampled to the volume's voxel size; the network predicts
its pose and a registration to the volume refines it. The results go to <run>/predictions/:

  poses.csv       one row per image: the nearest anatomical plane and the tilt from it, the
                  image centre and the slice normal in world mm, and the top three rows
                  m00 to m23 of the 4x4 matrix from image pixel (column, row, 0, 1) to world mm
  <image>.nii.gz  the slice placed in world space, to open over volume.nii.gz in any viewer
  <image>.png     the slice as the network saw it, beside the volume cut at its pose
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from PIL import Image

from augment import normalize_volume
from geometry import Pose, pixel_lattice, render_at_pose
from model import PoseRegressor, load_model, predict_pose
from refine import refine
from sampler import SIZE
from slices import (canvases_from_images, choose_scale, plane_facts, slice_patches, slice_to_world, write_placed_slice,
                    write_poses)


def place(net: PoseRegressor, features: torch.nn.Module, volume: torch.Tensor, canvases: np.ndarray,
          scale: float, pitch: float | np.ndarray = 1.0, refined: bool = True) -> tuple[torch.Tensor, Pose]:
    """Predict, and optionally refine, the poses of slices given as canvases.

    Args:
        net: the trained network.
        features: its input transform.
        volume: ``(D, H, W)`` volume in ``[0, 1]`` on the network's device.
        canvases: ``(N, C, C)`` canvases centred on their tissue.
        scale: voxels per slice pixel to read them at.
        pitch: voxels per canvas pixel.
        refined: refine the network's poses.

    Returns:
        ``(slices, poses)``: the ``(N, 1, SIZE, SIZE)`` slices on the CPU, and their poses in voxels.
    """
    slices = slice_patches(canvases, scale, pitch)
    device = volume.device
    pose = predict_pose(net, features, slices.to(device), tuple(volume.shape), scale)
    return slices, refine(volume, slices, pose) if refined else pose.to("cpu")


def main() -> None:
    """Read the images, place them, write the poses and figures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="image files: PNG, JPEG, TIFF or 2-D NIfTI")
    parser.add_argument("--run", required=True, help="run folder written by train.py")
    parser.add_argument("--pixel-size", type=float, help="pixel size of the images in mm (NIfTI files carry their own)")
    parser.add_argument("--masks", nargs="+", help="one tissue mask image per image, bright on tissue "
                        "(default: everything that differs from the border colour)")
    parser.add_argument("--invert", action=argparse.BooleanOptionalAction, default=None,
                        help="invert the image intensities (default: when the border is bright)")
    parser.add_argument("--fov", type=float, help="side of the slice the network sees, in mm "
                        "(default: the largest tissue divided by 0.9, within the trained range)")
    parser.add_argument("--no-refine", action="store_true", help="keep the network's poses")
    parser.add_argument("--out", help="output folder (default: <run>/predictions)")
    parser.add_argument("--anatomix-weights", help="local anatomix weights (default: download them)")
    args = parser.parse_args()

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, features, config = load_model(run / "model.pt", device, args.anatomix_weights)
    image = nib.load(run / "volume.nii.gz")
    voxel_mm = float(image.header.get_zooms()[0])
    volume = normalize_volume(torch.from_numpy(image.get_fdata(dtype="float32"))).to(device)

    canvases, valid, infos = canvases_from_images(args.images, args.pixel_size, voxel_mm, args.masks, args.invert)
    scale = choose_scale(valid, voxel_mm, config["sampler"]["scale_range"], args.fov)
    print(f"{len(args.images)} images on a {scale * voxel_mm * SIZE:.1f} mm field of view, "
          + ("network poses only" if args.no_refine else "network poses refined"))
    slices, pose = place(net, features, volume, canvases, scale, refined=not args.no_refine)

    names = [Path(p).name.split(".")[0] for p in args.images]
    matrices = [slice_to_world(pose.R[n].double().numpy(), pose.t[n].double().numpy(), info, image.affine)
                for n, info in enumerate(infos)]
    write_poses(out / "poses.csv", names, [info["shape"] for info in infos], matrices)
    cuts = render_at_pose(volume, pose.to(device), pixel_lattice(SIZE, SIZE, device))[:, 0].cpu().numpy()
    for n, (name, info) in enumerate(zip(names, infos)):
        write_placed_slice(out / f"{name}.nii.gz", info["image"], matrices[n])
        pair = np.concatenate([slices[n, 0].numpy(), cuts[n]], axis=1)
        Image.fromarray((np.clip(pair, 0, 1) * 255).astype(np.uint8)).save(out / f"{name}.png")
        facts = plane_facts(matrices[n], info["shape"])
        print(f"  {name}: {facts['plane']}, tilted {facts['tilt_deg']:.1f} deg, centre "
              f"({', '.join(f'{v:.1f}' for v in facts['centre'])}) mm")
    print(f"wrote {out / 'poses.csv'} and a .nii.gz and .png per image in {out}")


if __name__ == "__main__":
    main()
