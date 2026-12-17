"""Real slices: image files to network input, and their poses to world coordinates.

An image becomes a canvas of its tissue at one volume voxel per pixel (`canvas_from_image`),
the canvases of a set are centred on one square (`canvases_from_images`), and a square is
resampled to the network's slice at the chosen scale (`slice_patches`). `slice_to_world` maps
the pixels of the original image to world millimetres under a predicted pose.
"""

import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.ndimage import map_coordinates, median_filter, uniform_filter

from prepare import window
from sampler import SIZE

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
BORDER_PX = 5          # width of the border band read for the background
MEDIAN_PX = 5          # median filter before the tissue threshold
TISSUE_MIN = 4.0       # tissue differs from the background by at least this, on a 0-255 scale
NOISE_K = 5.0          # ...and by this many times the border's own spread
PART_MIN = 0.05        # parts of the tissue smaller than this share of the largest are dropped
PLANE_NAMES = ("sagittal", "coronal", "axial")   # the plane whose normal lies along world x, y, z
FILL = 0.9             # share of the slice side the largest tissue spans, when the field of view is automatic


def tissue_parts(raw: np.ndarray) -> np.ndarray:
    """A 2-D mask without its small parts (below `PART_MIN` of the largest), holes filled."""
    labelled, count = ndimage.label(raw)
    if count == 0:
        raise ValueError("no tissue found")
    sizes = ndimage.sum(raw, labelled, range(1, count + 1))
    return ndimage.binary_fill_holes(np.isin(labelled, 1 + np.flatnonzero(sizes >= PART_MIN * sizes.max())))


def read_image(path: str | Path) -> tuple[np.ndarray, float | None]:
    """Read an image file as ``(H, W, C)`` float32 on a 0-255 scale.

    PNG, JPEG, TIFF (8 or 16 bit) and anything else Pillow reads; colour images keep 3
    channels. A 2-D NIfTI is read with its first axis as the image columns.

    Args:
        path: the file.

    Returns:
        ``(image, pixel_mm)``: the image, and the pixel size of a NIfTI file (else ``None``).
    """
    path = Path(path)
    if path.name.endswith((".nii", ".nii.gz")):
        image = nib.load(path)
        data = np.asarray(image.dataobj, dtype=np.float32).squeeze()
        if data.ndim != 2:
            raise ValueError(f"{path} is not a 2-D image: shape {image.shape}")
        data, pixel_mm = data.T, float(image.header.get_zooms()[0])
    else:
        image = Image.open(path)
        if image.mode in ("1", "L", "P", "RGB", "RGBA", "CMYK", "LA", "YCbCr"):
            return np.asarray(image.convert("RGB"), dtype=np.float32), None
        data, pixel_mm = np.asarray(image, dtype=np.float32), None
        if data.ndim == 3:
            data = data[..., :3]
    lo, hi = float(data.min()), float(data.max())
    data = (data - lo) * (255.0 / max(hi - lo, 1e-8))
    return (data[..., None] if data.ndim == 2 else data), pixel_mm


def canvas_from_image(path: str | Path, pixel_mm: float | None, voxel_mm: float, mask_path: str | Path | None = None,
                      invert: bool | None = None, window_pct: tuple[float, float] = (0.1, 99.9),
                      floor: float = 0.05) -> tuple[np.ndarray, np.ndarray, dict]:
    """The tissue of one image, scaled to ``[floor, 1]`` on a zero background, at one voxel per pixel.

    Args:
        path: the image file.
        pixel_mm: its pixel size in mm; ``None`` takes a NIfTI file's own.
        voxel_mm: the volume's voxel size in mm.
        mask_path: an image that is bright on tissue; ``None`` finds the tissue as everything
            that differs from the colour of the image border, less parts under `PART_MIN` of the largest.
        invert: invert the intensities; ``None`` inverts when the border is bright.
        window_pct: percentiles of the tissue mapped onto ``[floor, 1]``.
        floor: value of the low percentile.

    Returns:
        ``(canvas, valid, info)``: the tissue's bounding box at one voxel per pixel, its tissue
        mask, and ``info`` with the image at full resolution (``"image"``), its shape, the
        tissue centre in image pixels (``"centre"``) and the image pixels per canvas pixel (``"stride"``).
    """
    rgb, header_mm = read_image(path)
    pixel_mm = pixel_mm or header_mm
    if pixel_mm is None:
        raise ValueError(f"{path}: give its pixel size")
    grey = rgb @ LUMA if rgb.shape[2] == 3 else rgb[..., 0]
    band = np.zeros(grey.shape, dtype=bool)
    band[:BORDER_PX], band[-BORDER_PX:], band[:, :BORDER_PX], band[:, -BORDER_PX:] = True, True, True, True
    if mask_path is not None:
        mask_image = read_image(mask_path)[0].max(axis=2)
        if mask_image.shape != grey.shape:
            raise ValueError(f"{mask_path} is {mask_image.shape}, the image is {grey.shape}")
        mask = mask_image > 127.5
    else:
        # Tissue differs from the border colour, in any channel, by more than the border's own noise.
        distance = np.abs(rgb - np.median(rgb[band], axis=0)).max(axis=2)
        spread = distance[band]
        threshold = max(TISSUE_MIN, NOISE_K * float(np.median(np.abs(spread - np.median(spread)))))
        mask = tissue_parts(median_filter(distance, size=MEDIAN_PX) > threshold)
    if invert is None:
        invert = float(np.median(grey[band])) > 127.0
    clean, _ = window(255.0 - grey if invert else grey, mask, window_pct, floor)

    # Box-filter the tissue, then read it at the voxel pitch about the centre of its bounding box;
    # a canvas pixel is tissue where at least half of the box under it is.
    stride = voxel_mm / pixel_mm
    width = max(int(round(stride)), 1)
    support = uniform_filter(mask.astype(np.float32), width, mode="constant")
    filled = uniform_filter(clean, width, mode="constant") / np.maximum(support, 1e-6)
    rows, cols = np.nonzero(mask)
    extent = np.array([rows.max() - rows.min() + 1, cols.max() - cols.min() + 1])
    centre = np.array([rows.min() + rows.max(), cols.min() + cols.max()]) / 2.0
    count = np.ceil(extent / stride).astype(int) + 2
    axes = [centre[a] + (np.arange(count[a]) - (count[a] - 1) / 2.0) * stride for a in (0, 1)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=0).reshape(2, -1)
    valid = map_coordinates(support, grid, order=1, mode="constant", cval=0.0) >= 0.5
    canvas = map_coordinates(filled, grid, order=1, mode="constant", cval=0.0) * valid
    canvas = canvas.reshape(count[0], count[1]).astype(np.float32)
    info = {"path": str(path), "image": clean, "shape": grey.shape, "centre": centre, "stride": float(stride),
            "pixel_mm": float(pixel_mm), "inverted": bool(invert)}
    return canvas, valid.reshape(count[0], count[1]), info


def canvases_from_images(paths: list[str], pixel_mm: float | None, voxel_mm: float,
                         mask_paths: list[str] | None = None, invert: bool | None = None,
                         window_pct: tuple[float, float] = (0.1, 99.9),
                         floor: float = 0.05) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Every image's canvas, centred on one zero square.

    Args:
        paths: the image files.
        pixel_mm: their pixel size in mm; ``None`` for NIfTI files.
        voxel_mm: the volume's voxel size in mm.
        mask_paths: one tissue mask per image, or ``None``.
        invert: see `canvas_from_image`.
        window_pct: see `canvas_from_image`.
        floor: see `canvas_from_image`.

    Returns:
        ``(images, valid, infos)``: ``(N, S, S)`` canvases, their tissue masks, and each image's
        `canvas_from_image` info with ``"offset"``, the canvas centre's offset from the square's centre.
    """
    if mask_paths is not None and len(mask_paths) != len(paths):
        raise ValueError(f"{len(mask_paths)} masks for {len(paths)} images")
    built = [canvas_from_image(path, pixel_mm, voxel_mm, None if mask_paths is None else mask_paths[i],
                               invert, window_pct, floor) for i, path in enumerate(paths)]
    side = int(np.ceil(1.1 * max(max(c.shape) for c, _, _ in built) / 16.0)) * 16
    images = np.zeros((len(built), side, side), dtype=np.float32)
    valid = np.zeros((len(built), side, side), dtype=bool)
    for n, (small, keep, info) in enumerate(built):
        top, left = (side - small.shape[0]) // 2, (side - small.shape[1]) // 2
        images[n, top:top + small.shape[0], left:left + small.shape[1]] = small
        valid[n, top:top + keep.shape[0], left:left + keep.shape[1]] = keep
        info["offset"] = np.array([top + (small.shape[0] - 1) / 2, left + (small.shape[1] - 1) / 2]) - (side - 1) / 2
    return images, valid, [info for _, _, info in built]


def choose_scale(valid: np.ndarray, voxel_mm: float, scale_range: tuple[float, float],
                 fov: float | None = None) -> float:
    """Voxels per slice pixel: from a field of view in mm, or so the largest tissue spans `FILL` of the slice.

    Args:
        valid: ``(N, C, C)`` tissue masks of the canvases, one voxel per pixel.
        voxel_mm: voxel size in mm.
        scale_range: the trained range; an automatic choice is kept inside it.
        fov: side of the slice in mm, or ``None``.

    Returns:
        The scale; a warning is printed when it lies outside ``scale_range``.
    """
    if fov is not None:
        scale = fov / (voxel_mm * SIZE)
    else:
        extent = max(max(np.ptp(np.nonzero(mask)[0]), np.ptp(np.nonzero(mask)[1])) + 1 for mask in valid)
        scale = extent / (FILL * SIZE)
    lo, hi = scale_range
    if not lo <= scale <= hi:
        print(f"warning: a {scale * voxel_mm * SIZE:.0f} mm field of view is outside the trained "
              f"{lo * voxel_mm * SIZE:.0f} to {hi * voxel_mm * SIZE:.0f} mm" + ("" if fov else "; using the nearest"))
        scale = scale if fov else min(max(scale, lo), hi)
    return float(scale)


def slice_patches(images: np.ndarray, scale: float, pitch: float | np.ndarray = 1.0, size: int = SIZE) -> torch.Tensor:
    """Resample square canvases about their centres to the network's slices.

    Args:
        images: ``(N, C, C)`` canvases, uint8 or float in ``[0, 1]``.
        scale: voxels per slice pixel.
        pitch: voxels per canvas pixel, one value or one per canvas.
        size: slice side in pixels.

    Returns:
        ``(N, 1, size, size)`` float32 slices; pixels beyond the canvas read 0.
    """
    count, height, width = images.shape
    source = torch.from_numpy(np.ascontiguousarray(images))
    source = source.float() / 255.0 if images.dtype == np.uint8 else source.float()
    step = float(scale) / torch.from_numpy(np.broadcast_to(np.asarray(pitch, dtype=np.float32), (count,)).copy())
    offsets = (torch.arange(size, dtype=torch.float32) - (size - 1) / 2)[None, :] * step[:, None]
    rows = 2.0 * (offsets + (height - 1) / 2) / (height - 1) - 1.0
    cols = 2.0 * (offsets + (width - 1) / 2) / (width - 1) - 1.0
    grid = torch.stack([cols[:, None, :].expand(count, size, size), rows[:, :, None].expand(count, size, size)], dim=-1)
    return F.grid_sample(source.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def slice_to_world(R: np.ndarray, t: np.ndarray, info: dict, affine: np.ndarray) -> np.ndarray:
    """The 4x4 matrix from pixel ``(column, row, 0, 1)`` of the original image to world mm.

    Args:
        R: ``(3, 3)`` rotation of the slice's pose, in voxels.
        t: ``(3,)`` centre of the slice's pose, in voxels.
        info: the image's info from `canvases_from_images`.
        affine: the volume's voxel-to-world affine.

    Returns:
        The matrix; its third column is the normal, as long as a pixel.
    """
    stride = info["stride"]
    (cy, cx), (oy, ox) = info["centre"], info["offset"]
    voxel = np.eye(4)
    voxel[:3, 0], voxel[:3, 1], voxel[:3, 2] = R[:, 2] / stride, R[:, 1] / stride, R[:, 0] / stride
    voxel[:3, 3] = t + R[:, 1] * (oy - cy / stride) + R[:, 2] * (ox - cx / stride)
    return affine @ voxel


def plane_facts(matrix: np.ndarray, shape: tuple[int, int]) -> dict:
    """The image centre in world mm, the unit normal, the nearest anatomical plane and the tilt from it.

    Args:
        matrix: `slice_to_world` matrix.
        shape: the image's ``(height, width)``.
    """
    centre = matrix @ np.array([(shape[1] - 1) / 2, (shape[0] - 1) / 2, 0.0, 1.0])
    normal = matrix[:3, 2] / np.linalg.norm(matrix[:3, 2])
    axis = int(np.argmax(np.abs(normal)))
    tilt = float(np.degrees(np.arccos(min(abs(normal[axis]), 1.0))))
    return {"centre": centre[:3], "normal": normal, "plane": PLANE_NAMES[axis], "tilt_deg": tilt}


POSE_COLUMNS = ("image", "width", "height", "plane", "tilt_deg", "centre_x_mm", "centre_y_mm", "centre_z_mm",
                "normal_x", "normal_y", "normal_z") + tuple(f"m{i}{j}" for i in range(3) for j in range(4))


def write_poses(path: str | Path, names: list[str], shapes: list[tuple[int, int]], matrices: list[np.ndarray]) -> None:
    """Write one row per image: its size, plane, tilt, centre and normal in world mm, and its matrix.

    Args:
        path: the CSV file.
        names: image names.
        shapes: image ``(height, width)``.
        matrices: `slice_to_world` matrices.
    """
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(POSE_COLUMNS)
        for name, shape, matrix in zip(names, shapes, matrices):
            facts = plane_facts(matrix, shape)
            writer.writerow([name, shape[1], shape[0], facts["plane"], f"{facts['tilt_deg']:.2f}",
                             *[f"{v:.4f}" for v in facts["centre"]], *[f"{v:.5f}" for v in facts["normal"]],
                             *[f"{v:.7g}" for v in matrix[:3].ravel()]])


def read_poses(path: str | Path) -> dict[str, tuple[np.ndarray, tuple[int, int]]]:
    """Read a poses CSV: image name to ``(4x4 matrix, (height, width))``."""
    poses = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            matrix = np.eye(4)
            matrix[:3] = np.array([float(row[f"m{i}{j}"]) for i in range(3) for j in range(4)]).reshape(3, 4)
            poses[row["image"]] = (matrix, (int(row["height"]), int(row["width"])))
    return poses


def write_placed_slice(path: str | Path, image: np.ndarray, matrix: np.ndarray) -> None:
    """Write an image in ``[0, 1]`` as a one-voxel-thick NIfTI placed in world space by ``matrix``."""
    data = np.round(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8).T[:, :, None]
    nib.save(nib.Nifti1Image(data, matrix), path)
