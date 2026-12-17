"""Tests of slices.py: image reading, canvases, and the image-to-world matrix."""

import nibabel as nib
import numpy as np
import torch
from PIL import Image

from geometry import Pose, pixel_lattice, render_at_pose, so3_exp
from slices import (canvas_from_image, canvases_from_images, read_image, read_poses, slice_patches, slice_to_world,
                    tissue_parts, write_placed_slice, write_poses)

AFFINE = np.array([[0.5, 0, 0, -10.0], [0, 0, -0.5, 20.0], [0, 0.5, 0, -5.0], [0, 0, 0, 1]])


def _volume() -> torch.Tensor:
    """A smooth random 64^3 volume inside a ball."""
    g = torch.Generator().manual_seed(0)
    v = torch.nn.functional.interpolate(torch.rand(1, 1, 8, 8, 8, generator=g), size=(64,) * 3, mode="trilinear")[0, 0]
    index = torch.arange(64, dtype=torch.float32) - 31.5
    ball = index.view(-1, 1, 1) ** 2 + index.view(1, -1, 1) ** 2 + index.view(1, 1, -1) ** 2 <= 26.0**2
    return (0.2 + 0.8 * v) * ball


def test_read_image_formats(tmp_path) -> None:
    """8-bit images keep their values; 16-bit TIFFs are rescaled to 0-255; a 2-D NIfTI brings its pixel size."""
    grey = np.random.default_rng(0).integers(0, 256, (20, 30)).astype(np.uint8)
    Image.fromarray(grey).save(tmp_path / "a.png")
    image, pixel_mm = read_image(tmp_path / "a.png")
    assert image.shape == (20, 30, 3) and np.array_equal(image[..., 0], grey) and pixel_mm is None
    deep = (grey.astype(np.uint16) * 200)
    Image.fromarray(deep).save(tmp_path / "b.tif")
    image, _ = read_image(tmp_path / "b.tif")
    assert image.shape == (20, 30, 1) and np.isclose(image.max(), 255) and np.isclose(image.min(), 0)
    nib.save(nib.Nifti1Image(grey.T.astype(np.float32), np.diag([0.25, 0.25, 1, 1])), tmp_path / "c.nii.gz")
    image, pixel_mm = read_image(tmp_path / "c.nii.gz")
    assert pixel_mm == 0.25 and np.allclose(image[..., 0], (grey - grey.min()) * 255.0 / (grey.max() - grey.min()))


def test_canvas_finds_tissue_on_a_bright_background(tmp_path) -> None:
    """Dark tissue on white is found, inverted to bright on 0, and read at one voxel per pixel."""
    image = np.full((120, 160, 3), 250, np.uint8)
    image[30:90, 40:120] = (90, 40, 120)
    Image.fromarray(image).save(tmp_path / "s.png")
    canvas, valid, info = canvas_from_image(tmp_path / "s.png", 0.1, 0.2)
    assert info["inverted"] and canvas.shape == (32, 42) and abs(int(valid.sum()) - 30 * 40) <= 8   # corners rounded
    assert canvas[~valid].max() == 0 and canvas[valid].min() > 0


def test_tissue_keeps_every_sizeable_part() -> None:
    """Two parts of tissue are both kept, holes filled; a speck is dropped."""
    raw = np.zeros((60, 60), bool)
    raw[5:25, 5:25], raw[30:50, 30:55], raw[2, 58] = True, True, True
    raw[10, 10] = False
    mask = tissue_parts(raw)
    assert mask[10, 10] and mask[40, 40] and not mask[2, 58]


def test_world_matrix_of_a_slice_at_a_known_pose(tmp_path) -> None:
    """A slice rendered at a known pose comes back with the matrix of that pose, and the network's slice matches it."""
    volume = _volume()
    R = so3_exp(torch.tensor([[0.3, -0.2, 0.5]]))
    t, s = torch.tensor([[33.0, 30.0, 32.0]]), 0.8
    height, width = 100, 90
    image = render_at_pose(volume, Pose(R, t, torch.tensor([s])), pixel_lattice(height, width, "cpu"))[0, 0].numpy()
    Image.fromarray((image * 255).astype(np.uint8)).save(tmp_path / "slice.png")
    R, t = R[0].double().numpy(), t[0].double().numpy()
    reference = AFFINE @ np.block([[np.stack([R[:, 2] * s, R[:, 1] * s, R[:, 0] * s], 1),
                                    (t - s * (R[:, 1] * (height - 1) / 2 + R[:, 2] * (width - 1) / 2))[:, None]],
                                   [np.zeros((1, 3)), np.ones((1, 1))]])
    canvases, _, infos = canvases_from_images([tmp_path / "slice.png"], s * 0.5, 0.5)
    info = infos[0]
    # The network's slice is centred on the canvas centre: this image point, at this voxel.
    centre = info["centre"] - info["offset"] * info["stride"]
    t_slice = t + s * (R[:, 1] * (centre[0] - (height - 1) / 2) + R[:, 2] * (centre[1] - (width - 1) / 2))
    assert np.allclose(slice_to_world(R, t_slice, info, AFFINE), reference, atol=1e-6)
    patch = slice_patches(canvases, 0.6, size=64)[0, 0]
    truth = render_at_pose(volume, Pose(torch.tensor(R[None]).float(), torch.tensor(t_slice[None]).float(),
                                        torch.tensor([0.6])), pixel_lattice(64, 64, "cpu"))[0, 0]
    tissue = (patch > 0) & (truth > 0)
    assert tissue.float().mean() > 0.3 and np.corrcoef(patch[tissue], truth[tissue])[0, 1] > 0.95


def test_poses_csv_and_placed_slice_round_trip(tmp_path) -> None:
    """The CSV gives back the matrices and sizes; the NIfTI carries the matrix as its affine."""
    matrix = np.array([[0.0, 0.1, 0.0, 5.0], [0.1, 0.0, 0.0, -3.0], [0.0, 0.0, -0.1, 2.0], [0, 0, 0, 1]])
    write_poses(tmp_path / "poses.csv", ["a", "b"], [(10, 20), (30, 40)], [matrix, 2 * matrix])
    back = read_poses(tmp_path / "poses.csv")
    assert np.allclose(back["a"][0], matrix) and back["b"][1] == (30, 40)
    write_placed_slice(tmp_path / "a.nii.gz", np.random.rand(10, 20), matrix)
    placed = nib.load(tmp_path / "a.nii.gz")
    assert placed.shape == (20, 10, 1) and np.allclose(placed.affine, matrix)
