"""Tests of augment.py."""

import kornia.enhance as KE
import torch

from augment import (KORNIA_COMPUTE_LUTS, KORNIA_MAP_LUTS, Brightness, Contrast, Gamma, IntensityAugmenter, Sharpness,
                     _compute_luts, _map_luts, outline_edit, random_cutout, tps_aug)


def _disc(B: int = 4, S: int = 64, radius: float = 20.0) -> torch.Tensor:
    """``(B, 1, S, S)`` bool discs at the centre."""
    index = torch.arange(S, dtype=torch.float32) - (S - 1) / 2
    disc = index.view(-1, 1) ** 2 + index.view(1, -1) ** 2 <= radius**2
    return disc.expand(B, 1, S, S).clone()


def test_clahe_tables_equal_kornias() -> None:
    """The faster CLAHE functions return kornia's values."""
    tiles = torch.rand(2, 4, 4, 1, 16, 16)
    luts = _compute_luts(tiles, clip=2.0)
    assert torch.equal(luts, KORNIA_COMPUTE_LUTS(tiles, clip=2.0))
    interp = torch.rand(2, 8, 8, 1, 8, 8)
    assert torch.equal(_map_luts(interp, luts), KORNIA_MAP_LUTS(interp, luts))


def test_formulas_equal_kornias() -> None:
    """Gamma, contrast, brightness and sharpness follow kornia's definitions."""
    x = torch.rand(3, 1, 32, 32)
    f = torch.tensor([0.7, 1.3, 1.0]).view(3, 1, 1, 1)
    assert torch.allclose(Gamma().transform(x, f, f), KE.adjust_gamma(x, f.view(-1), f.view(-1)), atol=1e-6)
    assert torch.allclose(Contrast().transform(x, f), KE.adjust_contrast(x, f.view(-1)), atol=1e-6)
    assert torch.allclose(Brightness().transform(x, f), KE.adjust_brightness(x, f.view(-1) - 1), atol=1e-6)
    assert torch.allclose(Sharpness().transform(x, f), KE.sharpness(x, f.view(-1)), atol=1e-6)


def test_intensity_tissue_group_leaves_the_background_alone() -> None:
    """Outside the tissue only the whole-slice transforms act; at p = 0 nothing changes."""
    x = torch.rand(8, 1, 64, 64)
    air = torch.zeros(8, 1, 64, 64, dtype=torch.bool)

    def fresh() -> IntensityAugmenter:
        torch.manual_seed(0)
        return IntensityAugmenter(p=1.0, generator=torch.Generator().manual_seed(0))

    out = fresh()(x, air)
    aug = fresh()
    torch.rand(8, generator=aug.generator)
    whole = aug.clahe(x)
    for transform in aug.whole:
        whole = transform(whole)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.equal(out, whole)
    assert torch.equal(IntensityAugmenter(p=0.0)(x, air), x)


def test_tps_warp_is_mild_and_marks_its_border() -> None:
    """At scale 0 the warp is the identity; at the default it moves pixels and leaves a border it marks."""
    x = torch.rand(4, 1, 64, 64)
    same, valid = tps_aug(x, scale=0.0)
    assert torch.allclose(same, x, atol=1e-4) and valid.all()
    warped, valid = tps_aug(x, generator=torch.Generator().manual_seed(1))
    assert not torch.allclose(warped, x, atol=1e-3)
    assert valid.float().mean() > 0.9


def test_cutout_zeroes_square_holes_on_tissue() -> None:
    """Holes are zero, lie on the tissue, and nothing else changes; p = 0 changes nothing."""
    x = torch.rand(16, 1, 64, 64) + 0.1
    tissue = _disc(16)
    out = random_cutout(x, p=1.0, n_holes=1, area=(0.01, 0.01), generator=torch.Generator().manual_seed(2), mask=tissue)
    holes = out == 0
    assert torch.equal(out[~holes], x[~holes])
    assert (holes.flatten(1).sum(1) == 36).all()            # sqrt(0.01 * 64 * 64) = 6.4 -> 6 x 6
    assert torch.equal(random_cutout(x, p=0.0, mask=tissue), x)


def test_outline_edit_removes_part_of_the_tissue() -> None:
    """Each edit removes a part of the tissue only; p = 0 removes nothing."""
    tissue = _disc(32)
    coords = torch.zeros(32, 3, 64, 64)
    R, t = torch.eye(3).expand(32, 3, 3), torch.zeros(32, 3)
    removed = outline_edit(tissue, lambda c: torch.ones_like(tissue), (10, 10, 10), coords, R, t, p=1.0,
                           generator=torch.Generator().manual_seed(3))
    assert not (removed & ~tissue).any()
    assert removed.flatten(1).any(1).float().mean() > 0.5
    assert not outline_edit(tissue, lambda c: torch.ones_like(tissue), (10, 10, 10), coords, R, t, p=0.0).any()
