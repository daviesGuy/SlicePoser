"""What the baselines share with scripts/predict.py: the run's volume, slices read from image files, poses.csv."""

import argparse
from pathlib import Path

import nibabel as nib
import torch

from augment import normalize_volume
from geometry import Pose
from sampler import SamplerConfig
from slices import canvases_from_images, choose_scale, slice_patches, slice_to_world, write_poses


def add_slice_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments of scripts/predict.py that choose the run, the slices and the output."""
    parser.add_argument("images", nargs="+", help="image files: PNG, JPEG, TIFF or 2-D NIfTI")
    parser.add_argument("--run", required=True, help="run folder written by scripts/train.py")
    parser.add_argument("--pixel-size", type=float, help="pixel size of the images in mm (NIfTI files carry their own)")
    parser.add_argument("--masks", nargs="+", help="one tissue mask image per image, bright on tissue")
    parser.add_argument("--invert", action=argparse.BooleanOptionalAction, default=None,
                        help="invert the image intensities (default: when the border is bright)")
    parser.add_argument("--fov", type=float, help="side of the slices in mm (default: as scripts/predict.py chooses)")
    parser.add_argument("--out", help="output folder (default: a folder named after the method in the run folder)")


def run_config(run: str | Path) -> dict:
    """The config of a SlicePoser run."""
    return torch.load(Path(run) / "model.pt", map_location="cpu", weights_only=True)["config"]


def run_sampler(run: str | Path, fov: float) -> tuple[SamplerConfig, torch.Tensor, torch.Tensor]:
    """The run's sampler at one field of view in mm, and its volume and mask.

    Args:
        run: the run folder.
        fov: side of every simulated slice in mm.

    Returns:
        ``(cfg, volume, mask)``.
    """
    image = nib.load(Path(run) / "volume.nii.gz")
    scale = fov / (float(image.header.get_zooms()[0]) * 256)
    cfg = SamplerConfig(**{**run_config(run)["sampler"], "scale_range": (scale, scale)})
    volume = torch.from_numpy(image.get_fdata(dtype="float32"))
    mask = torch.from_numpy(nib.load(Path(run) / "mask.nii.gz").get_fdata(dtype="float32"))
    return cfg, volume, mask


def read_slices(args: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor, float, list[dict], nib.Nifti1Image]:
    """The run's volume, scaled to ``[0, 1]``, and the images as the slices predict.py would read.

    Returns:
        ``(volume, slices, scale, infos, image)``: the volume, ``(N, 1, 256, 256)`` slices, their
        voxels per pixel, each image's info for `slices.slice_to_world`, and the volume's NIfTI image.
    """
    image = nib.load(Path(args.run) / "volume.nii.gz")
    voxel_mm = float(image.header.get_zooms()[0])
    canvases, valid, infos = canvases_from_images(args.images, args.pixel_size, voxel_mm, args.masks, args.invert)
    scale = choose_scale(valid, voxel_mm, run_config(args.run)["sampler"]["scale_range"], args.fov)
    volume = normalize_volume(torch.from_numpy(image.get_fdata(dtype="float32")))
    return volume, slice_patches(canvases, scale), scale, infos, image


def write_results(args: argparse.Namespace, method: str, infos: list[dict], pose: Pose,
                  image: nib.Nifti1Image) -> Path:
    """Write the poses as ``poses.csv`` in the format of predict.py; return its path."""
    out = Path(args.out) if args.out else Path(args.run) / method
    out.mkdir(parents=True, exist_ok=True)
    names = [Path(p).name.split(".")[0] for p in args.images]
    matrices = [slice_to_world(pose.R[n].double().numpy(), pose.t[n].double().numpy(), info, image.affine)
                for n, info in enumerate(infos)]
    write_poses(out / "poses.csv", names, [info["shape"] for info in infos], matrices)
    return out / "poses.csv"
