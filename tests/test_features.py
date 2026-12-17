"""Tests of features.py; the test with the released anatomix weights runs when ANATOMIX_WEIGHTS names the file."""

import os

import pytest
import torch

from features import MIND, STANDARDISE_EPS, Anatomix, AnatomixUnet, build_features


def test_anatomix_loads_either_key_style_and_standardises(tmp_path) -> None:
    """Weights saved from a compiled model or a plain one load; the output is standardised per pixel."""
    state = AnatomixUnet().state_dict()
    torch.save({f"_orig_mod.{k}": v for k, v in state.items()}, tmp_path / "compiled.pth")
    torch.save(state, tmp_path / "plain.pth")
    x = torch.rand(2, 1, 64, 64)
    a, b = Anatomix(tmp_path / "compiled.pth"), Anatomix(tmp_path / "plain.pth")
    out = a(x)
    assert out.shape == (2, 32, 64, 64) and torch.equal(out, b(x))
    assert not any(p.requires_grad for p in a.parameters())
    raw = a.unet(x)
    assert torch.allclose(out, (raw - raw.mean(1, keepdim=True)) / (raw.std(1, keepdim=True) + STANDARDISE_EPS))


@pytest.mark.skipif(not os.path.isfile(os.environ.get("ANATOMIX_WEIGHTS", "")), reason="ANATOMIX_WEIGHTS not set")
def test_released_anatomix_weights_load() -> None:
    """The released 2-D weights load strictly and give finite features."""
    features, channels = build_features("anatomix", "cpu", os.environ["ANATOMIX_WEIGHTS"])
    assert channels == 32 and torch.isfinite(features(torch.rand(1, 1, 64, 64))).all()


def test_mind_is_four_channels_in_the_unit_interval() -> None:
    """MIND-SSC maps (B, 1, H, W) to (B, 4, H, W) in [0, 1], unchanged by an affine change of intensity."""
    x = torch.rand(2, 1, 24, 27)
    out = MIND()(x)
    assert out.shape == (2, 4, 24, 27) and out.min() >= 0 and out.max() <= 1
    assert torch.allclose(MIND()(3 * x + 1), out, atol=1e-4)


def test_build_features_names() -> None:
    """Raw and MIND build without weights; an unknown name raises."""
    assert build_features("raw", "cpu")[1] == 1 and build_features("mind", "cpu")[1] == 4
    with pytest.raises(ValueError):
        build_features("sift", "cpu")
