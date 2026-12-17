"""Volume preparation: RAS axes, isotropic voxels, background 0, tissue in ``[floor, 1]``."""

from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to, resample_to_output
from PIL import Image
from scipy import ndimage


def otsu_threshold(values: np.ndarray) -> float:
    """Otsu's threshold of a 1-D sample: the level with maximum between-class variance.

    Args:
        values: finite samples.

    Returns:
        The threshold level.
    """
    hist, edges = np.histogram(values, bins=256)
    centres = (edges[:-1] + edges[1:]) / 2.0
    count = hist.cumsum()
    moment = (hist * centres).cumsum()
    weight_lo = count / count[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_lo = moment / count
        mean_hi = (moment[-1] - moment) / (count[-1] - count)
        variance = weight_lo * (1.0 - weight_lo) * (mean_lo - mean_hi) ** 2
    return float(edges[:-1][np.nanargmax(variance)])


def clean_mask(raw: np.ndarray, grow: int = 0) -> tuple[np.ndarray, int]:
    """Largest connected component of a boolean mask, holes filled, grown ``grow`` voxels.

    Args:
        raw: boolean array.
        grow: dilation iterations after filling; 0 grows nothing.

    Returns:
        ``(mask, components)``: the cleaned mask and how many components ``raw`` had.

    Raises:
        ValueError: if ``raw`` is empty.
    """
    labelled, components = ndimage.label(raw)
    if components == 0:
        raise ValueError("mask is empty")
    sizes = ndimage.sum(raw, labelled, range(1, components + 1))
    mask = ndimage.binary_fill_holes(labelled == int(np.argmax(sizes)) + 1)
    if grow > 0:
        mask = ndimage.binary_dilation(mask, iterations=grow)
    return mask, int(components)


def window(
    volume: np.ndarray, mask: np.ndarray, percentiles: tuple[float, float], floor: float
) -> tuple[np.ndarray, dict]:
    """Map in-mask values between two percentiles onto ``[floor, 1]``; zero outside.

    Args:
        volume: the array.
        mask: boolean tissue mask on the same grid.
        percentiles: ``(low, high)`` percentiles of the in-mask values.
        floor: where the low percentile lands; the darkest tissue stays above 0.

    Returns:
        ``(windowed float32, stats)``.
    """
    tissue = volume[mask]
    lo, hi = (float(np.percentile(tissue, p)) for p in percentiles)
    out = floor + (1.0 - floor) * (volume - lo) / max(hi - lo, 1e-8)
    out = np.clip(out, floor, 1.0)
    out[~mask] = 0.0
    stats = {
        "percentiles": list(percentiles), "lo": lo, "hi": hi, "floor": floor,
        "clipped_low_frac": float((tissue < lo).mean()),
        "clipped_high_frac": float((tissue > hi).mean()),
    }
    return np.ascontiguousarray(out, dtype=np.float32), stats


def crop_box(mask: np.ndarray, pad: int) -> tuple[tuple[slice, ...], np.ndarray]:
    """The mask's bounding box grown by ``pad`` voxels and clipped to the grid.

    Args:
        mask: boolean array.
        pad: voxels kept around the box on every side.

    Returns:
        ``(slices, origin)``: one slice per axis and the box's first voxel.
    """
    slices = []
    for axis in range(mask.ndim):
        others = tuple(a for a in range(mask.ndim) if a != axis)
        hit = np.flatnonzero(mask.any(axis=others))
        slices.append(slice(max(int(hit[0]) - pad, 0), min(int(hit[-1]) + 1 + pad, mask.shape[axis])))
    return tuple(slices), np.array([s.start for s in slices], dtype=float)


def block_mean(
    volume: np.ndarray, factor: int, axes: tuple[int, ...] | None = None
) -> np.ndarray:
    """Average an array over blocks of ``factor`` voxels along ``axes`` (all when ``None``), dropping any remainder."""
    reduce = set(range(volume.ndim)) if axes is None else {a % volume.ndim for a in axes}
    factors = [factor if axis in reduce else 1 for axis in range(volume.ndim)]
    cropped = volume[tuple(slice(0, (n // f) * f) for n, f in zip(volume.shape, factors))]
    blocked = cropped.reshape([m for n, f in zip(cropped.shape, factors) for m in (n // f, f)])
    return blocked.mean(axis=tuple(range(1, 2 * volume.ndim, 2)), dtype=np.float32)


def downsampled_affine(
    affine: np.ndarray, factor: int, axes: tuple[int, ...] | None = None
) -> np.ndarray:
    """The affine of an array reduced by `block_mean` with the same ``factor`` and ``axes``."""
    reduce = {0, 1, 2} if axes is None else {a % 3 for a in axes}
    out = np.array(affine, dtype=np.float64)
    first_centre = np.array([0.0, 0.0, 0.0, 1.0])
    for axis in reduce:
        out[:, axis] = affine[:, axis] * factor
        first_centre[axis] = (factor - 1) / 2.0
    out[:, 3] = affine @ first_centre
    return out


def to_isotropic(
    data: np.ndarray, affine: np.ndarray, zooms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a 3-D array to cubic voxels at its coarsest spacing.

    Finer axes are first averaged by the integer part of their ratio, so the linear resampling does not alias.

    Args:
        data: the array.
        affine: its 4x4 affine.
        zooms: its voxel sizes in mm.

    Returns:
        ``(data, affine)`` at ``max(zooms)`` on every axis.
    """
    target = float(zooms.max())
    reduced = np.array(zooms, dtype=float)
    for axis, zoom in enumerate(zooms):
        factor = int(np.floor(target / zoom + 1e-6))
        if factor > 1:
            data = block_mean(data, factor, axes=(axis,))
            affine = downsampled_affine(affine, factor, axes=(axis,))
            reduced[axis] = zoom * factor
    if np.allclose(reduced, target, rtol=1e-3):
        return data, affine
    image = resample_to_output(nib.Nifti1Image(data, affine), voxel_sizes=target, order=1)
    return np.asarray(image.dataobj, dtype=np.float32), np.array(image.affine, dtype=np.float64)


def prepare_volume(
    image: nib.Nifti1Image,
    mask: nib.Nifti1Image | None = None,
    spacing_mm: float | None = None,
    window_pct: tuple[float, float] = (0.1, 99.9),
    floor: float = 0.05,
    invert: bool = False,
    grow: int = 0,
    crop_pad: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Make a volume isotropic, reduce it, reorient it to RAS, mask it, scale it and crop it.

    Args:
        image: the volume.
        mask: tissue mask on any grid; ``None`` thresholds the volume (Otsu).
        spacing_mm: voxel size to average down to, an integer multiple of the source's;
            ``None`` keeps the source's. An anisotropic volume is first resampled to its
            coarsest spacing.
        window_pct: percentiles of the tissue mapped onto ``[floor, 1]``.
        floor: value of the low percentile.
        invert: invert the intensities first.
        grow: voxels to grow the mask by.
        crop_pad: crop to the mask's bounding box plus this many voxels; ``None`` keeps the grid.

    Returns:
        ``(volume, mask, affine, report)``: float32 ``(D, H, W)`` in RAS order with background
        0, its boolean mask, the voxel-to-world affine and a dict of what was done.
    """
    source_codes = "".join(nib.aff2axcodes(image.affine))
    data = np.asarray(image.dataobj, dtype=np.float32)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    data = np.nan_to_num(data)
    affine = np.array(image.affine, dtype=np.float64)
    zooms = np.array(image.header.get_zooms()[:3], dtype=float)

    iso_mm = None
    if not np.allclose(zooms, zooms.max(), rtol=0.01):
        data, affine = to_isotropic(data, affine, zooms)
        iso_mm = float(zooms.max())
        zooms = np.full(3, iso_mm)

    factor = 1
    if spacing_mm is not None:
        ratio = spacing_mm / zooms[0]
        factor = int(round(ratio))
        if factor < 1 or abs(ratio - factor) > 0.05 * factor:
            raise ValueError(f"spacing {spacing_mm} mm is not a multiple of the source's {zooms[0]:g} mm")
        if factor > 1:
            data = block_mean(data, factor)
            affine = downsampled_affine(affine, factor)
            zooms = zooms * factor

    # Reorient last, on the reduced array, so a fine source is never copied at full size.
    canonical = nib.as_closest_canonical(nib.Nifti1Image(data, affine))
    data = np.ascontiguousarray(np.asarray(canonical.dataobj, dtype=np.float32))
    affine = np.array(canonical.affine, dtype=np.float64)

    if mask is not None:
        mask_img = nib.as_closest_canonical(mask)
        if tuple(mask_img.shape[:3]) != data.shape or not np.allclose(mask_img.affine, affine, atol=1e-3):
            mask_img = resample_from_to(mask_img, (data.shape, affine), order=0)
        raw = np.asarray(mask_img.dataobj) > 0
        mask_source = "given"
    else:
        raw = data > otsu_threshold(data.ravel())
        mask_source = "otsu"
    support, components = clean_mask(raw, grow)

    if invert:
        data = -data
    data, window_stats = window(data, support, window_pct, floor)

    origin = None
    if crop_pad is not None:
        box, origin = crop_box(support, crop_pad)
        data, support = np.ascontiguousarray(data[box]), np.ascontiguousarray(support[box])
        affine[:3, 3] = affine[:3, :3] @ origin + affine[:3, 3]

    report = {
        "source": {
            "shape": list(image.shape), "axcodes": source_codes,
            "zooms_mm": [float(z) for z in image.header.get_zooms()[:3]],
        },
        "iso_resample_mm": iso_mm, "factor": factor, "invert": invert, "grow": grow,
        "shape": list(data.shape), "zooms_mm": zooms.tolist(), "affine": affine.tolist(),
        "crop_origin": None if origin is None else origin.astype(int).tolist(),
        "mask": {
            "source": mask_source, "components_before": components,
            "frac_of_grid": float(support.mean()),
            "volume_ml": float(support.sum() * np.prod(zooms) / 1000.0),
        },
        "window": window_stats,
    }
    return data, support, affine, report


def load_volume(path: str | Path) -> torch.Tensor:
    """A NIfTI volume as a float32 ``(D, H, W)`` tensor."""
    return torch.from_numpy(nib.load(path).get_fdata(dtype="float32"))


def save_prepared(folder: str | Path, volume: np.ndarray, mask: np.ndarray, affine: np.ndarray) -> None:
    """Write ``volume.nii.gz`` and ``mask.nii.gz``, and ``check.png``: three planes through the tissue, its outline in green."""
    folder = Path(folder)
    nib.save(nib.Nifti1Image(np.asarray(volume, dtype=np.float32), affine), folder / "volume.nii.gz")
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), folder / "mask.nii.gz")
    centre = np.array(np.nonzero(mask)).mean(axis=1).round().astype(int)
    panels = []
    for axis in range(3):
        cut = tuple(centre[axis] if a == axis else slice(None) for a in range(3))
        grey, edge = volume[cut].T[::-1], mask[cut].T[::-1]       # superior (or anterior) up
        rgb = np.stack([grey] * 3, axis=-1)
        rgb[edge & ~ndimage.binary_erosion(edge)] = (0.2, 1.0, 0.2)
        panels.append(Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)))
    sheet = Image.new("RGB", (sum(p.width for p in panels), max(p.height for p in panels)))
    for n, panel in enumerate(panels):
        sheet.paste(panel, (sum(p.width for p in panels[:n]), 0))
    sheet.save(folder / "check.png")
