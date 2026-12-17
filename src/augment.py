"""Augmentation of simulated slices, in three groups that can be switched on and off.

* intensity: CLAHE, gamma, sharpness and contrast on the whole slice, then brightness,
  inversion, a cubic Bezier curve, random convolution and Gaussian noise on tissue only;
  each with probability 0.5.
* geometric: an in-plane stretch (drawn with the pose, `sampler.stretch_matrices`) and a
  thin-plate-spline warp.
* destructive: square holes on tissue (cutout), and an edit of the tissue outline.

Slices are in ``[0, 1]``. Every draw but CLAHE's is made on the slices' device.
"""

import math
from collections.abc import Callable

import kornia.augmentation as K
import kornia.enhance.equalization as kornia_equalization
import torch
import torch.nn.functional as F
from kornia.geometry.transform import get_tps_transform, warp_image_tps
from torch import nn

from geometry import device_constant, normalised_to_voxel, voxel_to_normalised

GROUPS = ("intensity", "geometric", "destructive")
INTENSITY_P = 0.5                  # probability of each intensity transform
STRETCH = 0.5                      # largest in-plane axis ratio, minus 1
TPS_SCALE, TPS_GRID = 0.05, 5      # largest control-point shift in the [-1, 1] frame, points per axis
CUTOUT_P, CUTOUT_HOLES = 0.5, 4    # probability a slice is holed, holes per holed slice
CUTOUT_AREA = (0.002, 0.010)       # area of one hole as a fraction of the slice
OUTLINE_P = 0.5                    # probability a slice has its outline edited


KORNIA_COMPUTE_LUTS, KORNIA_MAP_LUTS = kornia_equalization._compute_luts, kornia_equalization._map_luts


def _compute_luts(tiles_x_im: torch.Tensor, num_bins: int = 256, clip: float = 40.0, diff: bool = False) -> torch.Tensor:
    """kornia's CLAHE lookup tables, every tile's histogram from one scatter-add instead of one call per tile.

    Args:
        tiles_x_im: ``(B, GH, GW, C, TH, TW)`` tiles.
        num_bins: histogram bins.
        clip: contrast limit; 0 turns clipping off.
        diff: use kornia's own differentiable version.

    Returns:
        ``(B, GH, GW, C, num_bins)`` tables, equal to kornia's.
    """
    if diff:
        return KORNIA_COMPUTE_LUTS(tiles_x_im, num_bins, clip, diff)
    b, gh, gw, c, th, tw = tiles_x_im.shape
    pixels = th * tw
    tiles = tiles_x_im.reshape(-1, pixels)
    index = (tiles * num_bins).long().clamp(0, num_bins - 1)
    inside = ((tiles >= 0) & (tiles <= 1)).to(tiles.dtype)
    histos = torch.zeros(len(tiles), num_bins, device=tiles.device, dtype=tiles.dtype).scatter_add_(1, index, inside)
    if clip > 0.0:
        histos.clamp_(max=max(clip * pixels // num_bins, 1))
        clipped = pixels - histos.sum(1)
        residual = torch.remainder(clipped, num_bins)
        histos += ((clipped - residual) / num_bins)[:, None]
        histos += torch.arange(num_bins, device=histos.device) < residual[:, None]
    luts = (torch.cumsum(histos, 1) * ((num_bins - 1) / pixels)).clamp(0, num_bins - 1).floor()
    return luts.view(b, gh, gw, c, num_bins)


def _map_luts(interp_tiles: torch.Tensor, luts: torch.Tensor) -> torch.Tensor:
    """kornia's CLAHE `_map_luts`, with its index tensors copied to the slices' device without a wait.

    Args:
        interp_tiles: ``(B, 2GH, 2GW, C, TH/2, TW/2)`` interpolation tiles.
        luts: ``(B, GH, GW, C, 256)`` LUTs.

    Returns:
        ``(B, 2GH, 2GW, 4, C, 256)`` the LUTs each tile interpolates.
    """
    num_imgs, gh, gw, c, _, _ = interp_tiles.shape
    j_idxs = torch.empty(0, 4, dtype=torch.long)
    if gh > 2:
        j_idxs = torch.tensor([[0, 0, 1, 1], [-1, -1, 0, 0]] * ((gh - 2) // 2))
        j_idxs += torch.arange(1, gh - 1).view(gh - 2, 1).div(2, rounding_mode="trunc")
    i_idxs = torch.empty(0, 4, dtype=torch.long)
    if gw > 2:
        i_idxs = torch.tensor([[0, 1, 0, 1], [-1, 0, -1, 0]] * ((gw - 2) // 2))
        i_idxs += torch.arange(1, gw - 1).view(gw - 2, 1).div(2, rounding_mode="trunc")
    j_idxs, i_idxs = j_idxs.to(luts.device, non_blocking=True), i_idxs.to(luts.device, non_blocking=True)
    out = torch.full((num_imgs, gh, gw, 4, c, luts.shape[-1]), -1, dtype=interp_tiles.dtype, device=interp_tiles.device)
    jh, iw = max(gh // 2 - 1, 1), max(gw // 2 - 1, 1)
    out[:, 0 :: gh - 1, 0 :: gw - 1, 0] = luts[:, 0 :: jh, 0 :: iw]
    out[:, 1:-1, 0 :: gw - 1, 0] = luts[:, j_idxs[:, 0], 0 :: iw]
    out[:, 1:-1, 0 :: gw - 1, 1] = luts[:, j_idxs[:, 2], 0 :: iw]
    out[:, 0 :: gh - 1, 1:-1, 0] = luts[:, 0 :: jh, i_idxs[:, 0]]
    out[:, 0 :: gh - 1, 1:-1, 1] = luts[:, 0 :: jh, i_idxs[:, 1]]
    out[:, 1:-1, 1:-1, :] = luts[:, j_idxs.repeat(max(gh - 2, 1), 1, 1).permute(1, 0, 2), i_idxs.repeat(max(gw - 2, 1), 1, 1)]
    return out


# kornia's CLAHE with the two functions above: the same tables, faster on a GPU.
kornia_equalization._compute_luts = _compute_luts
kornia_equalization._map_luts = _map_luts


def normalize_volume(volume: torch.Tensor) -> torch.Tensor:
    """Scale a volume to ``[0, 1]`` by its minimum and maximum; a constant volume maps to 0."""
    vmin, vmax = volume.min(), volume.max()
    return (volume - vmin) / (vmax - vmin).clamp_min(1e-8)


class BezierIntensityCurve(nn.Module):
    """Remap each slice through a random cubic Bezier curve, which need not be monotonic.

    The curve's ends are 0 and 1 in either order; its two inner control heights are uniform in ``[0, 1]``.

    Args:
        p: probability per slice.
        steps: entries of the lookup table sampled along each curve.
        generator: generator on the slices' device.
    """

    def __init__(self, p: float = 0.5, steps: int = 256, generator: torch.Generator | None = None) -> None:
        super().__init__()
        self.p, self.steps, self.generator = p, steps, generator

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Remap ``(B, 1, H, W)`` slices in ``[0, 1]``."""
        B, _, H, W = patches.shape
        device = patches.device
        y0 = (torch.rand(B, generator=self.generator, device=device) < 0.5).float()
        y3 = 1.0 - y0
        y1 = torch.rand(B, generator=self.generator, device=device)
        y2 = torch.rand(B, generator=self.generator, device=device)
        t = torch.linspace(0.0, 1.0, self.steps, device=device)
        lut = (y0[:, None] * (1.0 - t) ** 3 + y1[:, None] * 3.0 * (1.0 - t) ** 2 * t
               + y2[:, None] * 3.0 * (1.0 - t) * t**2 + y3[:, None] * t**3).clamp(0.0, 1.0)
        idx = (patches.clamp(0.0, 1.0) * (self.steps - 1)).long().reshape(B, -1)
        remapped = torch.gather(lut, 1, idx).reshape(B, 1, H, W)
        apply = torch.rand(B, generator=self.generator, device=device) < self.p
        return torch.where(apply.view(B, 1, 1, 1), remapped, patches)


class RandomConvolution(nn.Module):
    """Convolve each slice with a random Gaussian kernel, rescale to ``[0, 1]`` and blend it in (Xu et al., 2020).

    Args:
        p: probability per slice.
        sizes: kernel sizes, one drawn per slice.
        generator: generator on the slices' device.
    """

    def __init__(self, p: float = 0.5, sizes: tuple[int, ...] = (3, 5, 7),
                 generator: torch.Generator | None = None) -> None:
        super().__init__()
        self.p, self.sizes, self.generator = p, sizes, generator

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Convolve ``(B, 1, H, W)`` slices in ``[0, 1]``."""
        B, _, H, W = patches.shape
        device = patches.device
        # One grouped convolution at the largest size, each slice's kernel zero outside its own k x k block.
        choice = torch.randint(len(self.sizes), (B,), generator=self.generator, device=device)
        half = device_constant(tuple(self.sizes), device, torch.long)[choice] // 2
        kmax = max(self.sizes)
        offset = (torch.arange(kmax, device=device) - kmax // 2).abs()
        inside = (offset[None, :, None] <= half[:, None, None]) & (offset[None, None, :] <= half[:, None, None])
        weight = torch.randn(B, 1, kmax, kmax, generator=self.generator, device=device) * inside[:, None]
        pad = kmax // 2
        group = F.pad(patches, (pad,) * 4, mode="reflect").reshape(1, B, H + 2 * pad, W + 2 * pad)
        conv = F.conv2d(group, weight, groups=B).reshape(B, 1, H, W)
        mn, mx = conv.amin((2, 3), keepdim=True), conv.amax((2, 3), keepdim=True)
        conv = (conv - mn) / (mx - mn).clamp_min(1e-6)
        alpha = torch.rand(B, 1, 1, 1, generator=self.generator, device=device)
        mixed = alpha * conv + (1.0 - alpha) * patches
        apply = torch.rand(B, generator=self.generator, device=device) < self.p
        return torch.where(apply.view(B, 1, 1, 1), mixed, patches)


class _PerPatch(nn.Module):
    """A kornia intensity formula applied to each slice with probability ``p``, its factors uniform in ``ranges``.

    Args:
        p: probability per slice.
        generator: generator on the slices' device.
    """

    ranges: dict[str, tuple[float, float]] = {}

    def __init__(self, p: float = 0.5, generator: torch.Generator | None = None) -> None:
        super().__init__()
        self.p, self.generator = p, generator

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Transform ``(B, C, H, W)`` slices."""
        B, device = len(patches), patches.device
        factors = {name: lo + (hi - lo) * torch.rand(B, 1, 1, 1, generator=self.generator, device=device)
                   for name, (lo, hi) in self.ranges.items()}
        apply = torch.rand(B, 1, 1, 1, generator=self.generator, device=device) < self.p
        return torch.where(apply, self.transform(patches, **factors), patches)


class Gamma(_PerPatch):
    """``gain * x ** gamma``, clamped to ``[0, 1]``."""

    ranges = {"gamma": (0.4, 2.0), "gain": (0.8, 1.2)}

    def transform(self, x: torch.Tensor, gamma: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        """The formula at ``(B, 1, 1, 1)`` factors."""
        return torch.clamp(gain * torch.pow(x, gamma), 0.0, 1.0)


class Contrast(_PerPatch):
    """``x * factor``, clamped to ``[0, 1]``."""

    ranges = {"factor": (0.4, 1.8)}

    def transform(self, x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
        """The formula at a ``(B, 1, 1, 1)`` factor."""
        return (x * factor).clamp(min=0.0, max=1.0)


class Brightness(_PerPatch):
    """``x + factor - 1``, clamped to ``[0, 1]``."""

    ranges = {"factor": (0.6, 1.4)}

    def transform(self, x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
        """The formula at a ``(B, 1, 1, 1)`` factor."""
        return (x + (factor - 1)).clamp(min=0.0, max=1.0)


class Invert(_PerPatch):
    """``1 - x``."""

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """The formula."""
        return 1.0 - x


class GaussianNoise(_PerPatch):
    """``x`` plus Gaussian noise of standard deviation 0.05."""

    std = 0.05

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """The formula."""
        return x + (torch.randn(x.shape, generator=self.generator, device=x.device, dtype=x.dtype) * self.std + 0.0)


class Sharpness(_PerPatch):
    """A blend of each slice with its 3x3 smoothing, border kept, as `kornia.enhance.sharpness`."""

    ranges = {"factor": (0.0, 50.0)}

    def transform(self, x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
        """The formula at a ``(B, 1, 1, 1)`` factor."""
        C = x.shape[1]
        kernel = device_constant((1, 1, 1, 1, 5, 1, 1, 1, 1), x.device, x.dtype).view(1, 1, 3, 3).repeat(C, 1, 1, 1) / 13
        degenerate = torch.clamp(F.conv2d(x, kernel, bias=None, stride=1, groups=C), 0.0, 1.0)
        inner = F.pad(torch.ones_like(degenerate), [1, 1, 1, 1]) == 1
        result = torch.where(inner, F.pad(degenerate, [1, 1, 1, 1]), x)
        res = result + (x - result) * factor
        blended = torch.where((factor > 0.0) & (factor < 1.0), res, torch.clamp(res, 0, 1))
        return torch.where(factor == 0.0, result, torch.where(factor == 1.0, x, blended))


class IntensityAugmenter(nn.Module):
    """The intensity group: four transforms on the whole slice, then five on tissue only.

    Args:
        p: probability of each transform per slice.
        generator: generator on the slices' device; CLAHE draws its clip limit from the global CPU generator.
    """

    def __init__(self, p: float = INTENSITY_P, generator: torch.Generator | None = None) -> None:
        super().__init__()
        self.p, self.generator = p, generator
        self.clahe = K.RandomClahe(clip_limit=(0.5, 2.5), p=1.0)
        self.whole = nn.ModuleList([Gamma(p, generator), Sharpness(p, generator), Contrast(p, generator)])
        self.tissue = nn.ModuleList([
            Brightness(p, generator), Invert(p, generator), BezierIntensityCurve(p=p, generator=generator),
            RandomConvolution(p=p, generator=generator), GaussianNoise(p, generator),
        ])

    def forward(self, patches: torch.Tensor, tissue: torch.Tensor | None = None) -> torch.Tensor:
        """Augment ``(B, 1, H, W)`` slices in ``[0, 1]``.

        Args:
            patches: the slices.
            tissue: optional ``(B, 1, H, W)`` bool; the second group changes only these pixels.

        Returns:
            The augmented slices.
        """
        apply = torch.rand(len(patches), generator=self.generator, device=patches.device) < self.p
        whole = torch.where(apply.view(-1, 1, 1, 1), self.clahe(patches), patches)
        for transform in self.whole:
            whole = transform(whole)
        out = whole
        for transform in self.tissue:
            out = transform(out)
        return torch.where(tissue, out, whole) if tissue is not None else out


def tps_aug(patches: torch.Tensor, scale: float = TPS_SCALE, grid: int = TPS_GRID,
            generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp each slice with its own random thin-plate spline.

    Args:
        patches: ``(B, C, S, S)`` slices.
        scale: largest shift of a control point on each axis, in the ``[-1, 1]`` frame.
        grid: control points per axis.
        generator: CPU generator.

    Returns:
        ``(warped, valid)``: the warped slices, and ``(B, 1, S, S)`` bool, False where the
        warp reads from outside the slice.
    """
    B, C, _, _ = patches.shape
    ticks = torch.linspace(-1.0, 1.0, grid)
    gy, gx = torch.meshgrid(ticks, ticks, indexing="ij")
    src = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1).unsqueeze(0).expand(B, -1, -1)
    dst = src + (2.0 * torch.rand(src.shape, generator=generator) - 1.0) * scale
    # Fitted on the CPU, then applied on the slices' device; the warp maps output pixels back to the input.
    kernel_w, affine_w, src = (w.to(patches.device, non_blocking=True) for w in (*get_tps_transform(dst, src), src))
    ones = torch.ones_like(patches[:, :1])
    warped = warp_image_tps(torch.cat([patches, ones], dim=1), src, kernel_w, affine_w, align_corners=True)
    return warped[:, :C], warped[:, C:] > 0.999


def random_cutout(patches: torch.Tensor, p: float = CUTOUT_P, n_holes: int = CUTOUT_HOLES,
                  area: tuple[float, float] = CUTOUT_AREA, generator: torch.Generator | None = None,
                  mask: torch.Tensor | None = None) -> torch.Tensor:
    """Set square holes in a batch of slices to zero.

    Args:
        patches: ``(B, 1, S, S)`` slices.
        p: probability a slice gets its holes.
        n_holes: holes per holed slice; they may overlap.
        area: range of the area of one hole as a fraction of the slice, drawn uniformly per hole.
        generator: generator on the slices' device.
        mask: optional ``(B, 1, S, S)`` bool tissue; holes are centred on it where it is not empty.

    Returns:
        A copy of the slices with the holes.
    """
    B, _, S, _ = patches.shape
    device = patches.device
    index = torch.arange(S, device=device)
    where = torch.ones(B, S * S, dtype=torch.bool, device=device)
    if mask is not None:
        tissue = mask.flatten(1)
        where = torch.where(tissue.any(1, keepdim=True), tissue, where)
    centre = torch.multinomial(where.float(), n_holes, replacement=True, generator=generator)
    fraction = area[0] + (area[1] - area[0]) * torch.rand(B, n_holes, generator=generator, device=device)
    side = (fraction * S * S).sqrt().round().long().clamp(1, S)
    row = (centre // S - side // 2).clamp(min=0).minimum(S - side)
    col = (centre % S - side // 2).clamp(min=0).minimum(S - side)
    rows = (index >= row[..., None]) & (index < (row + side)[..., None])
    cols = (index >= col[..., None]) & (index < (col + side)[..., None])
    holes = (rows[..., :, None] & cols[..., None, :]).any(1)
    holed = torch.rand(B, generator=generator, device=device) < p
    return patches.masked_fill((holes & holed[:, None, None])[:, None], 0.0)


def _disc_piece(support: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """1 to 3 discs of radius 15 to 30 pixels centred on random outline pixels, within ``(B, 1, S, S)`` tissue."""
    B, _, S, _ = support.shape
    device = support.device
    outline = (support & ~(-F.max_pool2d(-support.float(), 3, stride=1, padding=1) > 0.5)).flatten(1)
    has = outline.any(1, keepdim=True)
    pick = torch.multinomial((outline | ~has).float(), 3, replacement=True, generator=generator)
    count = torch.randint(1, 4, (B, 1), generator=generator, device=device)
    radii = torch.randint(15, 31, (B, 3), generator=generator, device=device).float()
    radii = torch.where((torch.arange(3, device=device) < count) & has, radii, -1.0)
    index = torch.arange(S, device=device, dtype=torch.float32)
    d2 = ((index.view(1, 1, S, 1) - (pick // S).float()[:, :, None, None]) ** 2
          + (index.view(1, 1, 1, S) - (pick % S).float()[:, :, None, None]) ** 2)
    return support & (d2 <= radii[:, :, None, None] ** 2).any(1, keepdim=True)


def _projection(support: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """Each pixel's distance from the slice centre along one random direction per slice, ``(B, 1, S, S)``."""
    B, _, S, _ = support.shape
    device = support.device
    theta = torch.rand(B, generator=generator, device=device) * (2.0 * math.pi)
    index = torch.arange(S, device=device, dtype=torch.float32) - (S - 1) / 2
    return (index.view(1, 1, 1, S) * torch.cos(theta).view(B, 1, 1, 1)
            + index.view(1, 1, S, 1) * torch.sin(theta).view(B, 1, 1, 1))


def _cut_piece(support: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """All tissue beyond a straight line in a random direction, 10 to 30% of it."""
    B = support.shape[0]
    u = _projection(support, generator)
    fraction = 0.10 + 0.20 * torch.rand(B, generator=generator, device=u.device)
    ordered = torch.where(support, u, torch.inf).flatten(1).sort(1).values
    count = support.flatten(1).sum(1)
    cut_at = ((1.0 - fraction) * (count - 1)).round().long().clamp_min(0)
    return support & (u > ordered.gather(1, cut_at.view(B, 1)).view(B, 1, 1, 1))


def _erosion_piece(support: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """A band along the outline whose depth rises from 0 to 12 pixels across the tissue in a random direction."""
    u = _projection(support, generator)
    low = torch.where(support, u, torch.inf).amin((1, 2, 3), keepdim=True)
    high = torch.where(support, u, -torch.inf).amax((1, 2, 3), keepdim=True)
    allowed = 12.0 * (u - low) / (high - low).clamp_min(1e-6)
    depth = eroded = support.float()           # depth: Chebyshev distance to the outside, from 3x3 erosions
    for _ in range(12):
        eroded = -F.max_pool2d(-eroded, 3, stride=1, padding=1)
        depth = depth + eroded
    return support & (depth <= allowed)


def _tilt_piece(support: torch.Tensor, support_at: Callable[[torch.Tensor], torch.Tensor],
                shape: tuple[int, int, int], coords: torch.Tensor, R: torch.Tensor, t: torch.Tensor,
                generator: torch.Generator | None) -> torch.Tensor:
    """The tissue outside the mask of the plane turned 5 to 20 degrees about an in-plane axis through the centre.

    Args:
        support: ``(B, 1, S, S)`` tissue.
        support_at: reads the tissue mask at ``(B, 3, S, S)`` coordinates.
        shape: volume shape ``(D, H, W)``.
        coords: ``(B, 3, S, S)`` coordinates of the slices' pixels, ``[-1, 1]`` frame.
        R: ``(B, 3, 3)`` slice rotations.
        t: ``(B, 3)`` slice centres in voxels.
        generator: generator on the slices' device.

    Returns:
        ``(B, 1, S, S)`` bool.
    """
    B = R.shape[0]
    device = R.device
    angle = torch.deg2rad(5.0 + 15.0 * torch.rand(B, generator=generator, device=device))
    angle = angle * torch.where(torch.rand(B, generator=generator, device=device) < 0.5, -1.0, 1.0)
    other = torch.randint(1, 3, (B,), generator=generator, device=device)
    c, s = torch.cos(angle), torch.sin(angle)
    b = torch.arange(B, device=device)
    Q = torch.eye(3, device=device).repeat(B, 1, 1)
    Q[b, 0, 0], Q[b, 0, other], Q[b, other, 0], Q[b, other, other] = c, -s, s, c
    turn = R @ Q @ R.transpose(1, 2)
    centre = t.view(B, 3, 1, 1)
    voxels = normalised_to_voxel(coords, shape) - centre
    turned = torch.einsum("bij,bjhw->bihw", turn, voxels) + centre
    return support & ~support_at(voxel_to_normalised(turned, shape))


def outline_edit(support: torch.Tensor, support_at: Callable[[torch.Tensor], torch.Tensor],
                 shape: tuple[int, int, int], coords: torch.Tensor, R: torch.Tensor, t: torch.Tensor,
                 p: float = OUTLINE_P, generator: torch.Generator | None = None) -> torch.Tensor:
    """The tissue to remove from each slice: discs, a straight cut, an erosion or a tilt, one at random.

    Args:
        support: ``(B, 1, S, S)`` tissue at the slices' pixels.
        support_at: reads the tissue mask at ``(B, 3, S, S)`` coordinates.
        shape: volume shape ``(D, H, W)``.
        coords: ``(B, 3, S, S)`` coordinates of the slices' pixels, ``[-1, 1]`` frame.
        R: ``(B, 3, 3)`` slice rotations.
        t: ``(B, 3)`` slice centres in voxels.
        p: probability a slice is edited.
        generator: generator on the slices' device.

    Returns:
        ``(B, 1, S, S)`` bool, a subset of ``support``.
    """
    B = support.shape[0]
    device = support.device
    pieces = torch.stack([
        _disc_piece(support, generator),
        _cut_piece(support, generator),
        _erosion_piece(support, generator),
        _tilt_piece(support, support_at, shape, coords, R, t, generator),
    ])
    choice = torch.randint(4, (B,), generator=generator, device=device)
    chosen = torch.rand(B, generator=generator, device=device) < p
    return pieces[choice, torch.arange(B, device=device)] & chosen.view(B, 1, 1, 1)
