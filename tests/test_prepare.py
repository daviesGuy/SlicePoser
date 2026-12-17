"""Tests of prepare.py, on a synthetic volume stored in LIA order."""

import nibabel as nib
import numpy as np
import pytest

from prepare import block_mean, clean_mask, downsampled_affine, otsu_threshold, prepare_volume, save_prepared, window

SHAPE = (16, 20, 24)
LIA = np.array([[-1.0, 0, 0, 8], [0, 0, 1, -12], [0, -1, 0, 10], [0, 0, 0, 1]])   # axes to -x, -z, +y


def _image(affine: np.ndarray = LIA, shape: tuple[int, int, int] = SHAPE) -> tuple[nib.Nifti1Image, np.ndarray]:
    """A noisy ellipsoid of tissue and one bright speck apart from it."""
    grid = np.mgrid[:shape[0], :shape[1], :shape[2]]
    blob = sum(((g - (n - 1) / 2.0) / (0.3 * n)) ** 2 for g, n in zip(grid, shape)) <= 1.0
    data = np.zeros(shape, np.float32)
    data[blob] = 100.0 + np.random.default_rng(0).normal(0.0, 5.0, blob.sum())
    data[1, 1, 1] = 100.0
    return nib.Nifti1Image(data, affine), blob


def _ras(array: np.ndarray) -> np.ndarray:
    """An LIA array reordered to RAS."""
    return np.asarray(nib.as_closest_canonical(nib.Nifti1Image(array.astype(np.uint8), LIA)).dataobj) > 0


def test_mask_helpers() -> None:
    """Otsu splits two levels; the clean keeps the largest part, fills holes and grows; the window maps to [floor, 1]."""
    rng = np.random.default_rng(1)
    assert 3.0 < otsu_threshold(np.concatenate([rng.normal(0, 1, 1000), rng.normal(10, 1, 300)])) < 7.0
    raw = np.zeros((10, 10, 10), bool)
    raw[2:8, 2:8, 2:8], raw[5, 5, 5], raw[0, 0, 0] = True, False, True
    mask, parts = clean_mask(raw)
    assert parts == 2 and mask.sum() == 216 and clean_mask(raw, grow=1)[0][1, 5, 5]
    volume = np.arange(1000, dtype=np.float32).reshape(10, 10, 10)
    out, _ = window(volume, volume >= 500, (0.0, 100.0), 0.05)
    assert np.all(out[volume < 500] == 0) and np.isclose(out[volume >= 500].min(), 0.05) and np.isclose(out.max(), 1)


def test_prepare_gives_ras_with_background_zero() -> None:
    """The volume comes back in RAS order, its tissue in [floor, 1], background and speck at 0."""
    image, blob = _image()
    volume, mask, affine, report = prepare_volume(image, floor=0.05)
    assert volume.shape == (16, 24, 20) and "".join(nib.aff2axcodes(affine)) == "RAS"
    assert np.array_equal(volume > 0, mask) and np.array_equal(mask, _ras(blob))
    assert volume[mask].min() >= 0.05 - 1e-6 and report["mask"]["source"] == "otsu"
    _, given, _, report = prepare_volume(image, mask=nib.Nifti1Image(blob.astype(np.uint8), LIA))
    assert np.array_equal(given, _ras(blob)) and report["mask"]["source"] == "given"


def test_prepare_spacing_and_anisotropy() -> None:
    """A coarser spacing averages blocks; an anisotropic source becomes isotropic at its coarsest axis, in place."""
    image, _ = _image()
    volume, _, affine, report = prepare_volume(image, spacing_mm=2.0)
    assert volume.shape == (8, 12, 10) and np.allclose(np.abs(np.diag(affine)[:3]), 2.0)
    with pytest.raises(ValueError):
        prepare_volume(image, spacing_mm=1.5)
    aniso = LIA.copy()
    aniso[:, 2] *= 2.0
    image, blob = _image(aniso, (16, 20, 12))
    _, mask, affine, report = prepare_volume(image)
    assert report["iso_resample_mm"] == 2.0 and np.allclose(np.abs(np.diag(affine)[:3]), 2.0)
    centre = lambda a, m: (a @ np.r_[np.array(np.nonzero(m)).mean(axis=1), 1.0])[:3]   # noqa: E731
    assert np.allclose(centre(aniso, blob), centre(affine, mask), atol=1.0)


def test_crop_keeps_world_coordinates() -> None:
    """Cropping to the tissue moves the affine with it."""
    image, _ = _image()
    _, full_mask, full_affine, _ = prepare_volume(image)
    _, mask, affine, _ = prepare_volume(image, crop_pad=1)
    hit = np.array(np.nonzero(full_mask))
    assert mask.shape == tuple(hit.max(axis=1) - hit.min(axis=1) + 3)
    assert np.allclose(full_affine @ np.r_[hit.mean(axis=1), 1.0], affine @ np.r_[np.array(np.nonzero(mask)).mean(axis=1), 1.0])


def test_block_mean_and_its_affine() -> None:
    """Each output voxel is its block's mean, and the affine puts it at the block's centre."""
    volume = np.random.default_rng(0).random((6, 4, 8)).astype(np.float32)
    assert np.allclose(block_mean(volume, 2), volume.reshape(3, 2, 2, 2, 4, 2).mean(axis=(1, 3, 5)))
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    reduced = downsampled_affine(affine, 2)
    assert np.allclose(reduced @ [0, 0, 0, 1], affine @ [0.5, 0.5, 0.5, 1]) and np.allclose(np.diag(reduced)[:3], 1.0)


def test_save_prepared_writes_the_run_files(tmp_path) -> None:
    """The volume, mask and check figure are written, the volume and affine exactly."""
    volume, mask, affine, _ = prepare_volume(_image()[0])
    save_prepared(tmp_path, volume, mask, affine)
    back = nib.load(tmp_path / "volume.nii.gz")
    assert np.array_equal(np.asarray(back.dataobj), volume) and np.allclose(back.affine, affine)
    assert np.array_equal(np.asarray(nib.load(tmp_path / "mask.nii.gz").dataobj) > 0, mask)
    assert (tmp_path / "check.png").stat().st_size > 0
