"""Tests of loader.py."""

import pytest
import torch

from augment import normalize_volume
from loader import SliceLoader
from sampler import SIZE, SamplerConfig, sample_slices


def _volume() -> tuple[torch.Tensor, torch.Tensor]:
    """A 40^3 volume of noise inside a ball, and the ball."""
    index = torch.arange(40, dtype=torch.float32) - 19.5
    ball = (index.view(-1, 1, 1) ** 2 + index.view(1, -1, 1) ** 2 + index.view(1, 1, -1) ** 2) <= 16.0**2
    return torch.rand(40, 40, 40, generator=torch.Generator().manual_seed(0)) * ball, ball.float()


def test_batches_without_augmentation_are_the_slices_at_their_poses() -> None:
    """With no augmentation a batch is the volume, scaled to [0, 1], read at the returned poses."""
    volume, mask = _volume()
    loader = SliceLoader(volume, SamplerConfig(), batch_size=3, steps=2, augment=(), seed=0)
    batches = list(loader)
    assert len(batches) == 2
    slices, pose = batches[0]
    assert slices.shape == (3, 1, SIZE, SIZE) and pose.R.shape == (3, 3, 3)
    assert torch.allclose(slices, sample_slices(normalize_volume(volume), pose), atol=1e-6)


def test_a_seed_reproduces_the_batches() -> None:
    """Two loaders with one seed give the same batches, augmentation included."""
    volume, mask = _volume()
    out = []
    for _ in range(2):
        torch.manual_seed(0)
        out.append(SliceLoader(volume, SamplerConfig(), batch_size=4, steps=1, mask=mask, seed=5).batch())
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1].t, out[1][1].t)


def test_augmentation_changes_slices_not_poses() -> None:
    """The augmented batch differs from the plain one; the poses are the same draws."""
    volume, mask = _volume()
    plain = SliceLoader(volume, SamplerConfig(), batch_size=4, steps=1, augment=(), seed=1).batch()
    torch.manual_seed(1)
    augmented = SliceLoader(volume, SamplerConfig(), batch_size=4, steps=1, mask=mask, augment=("intensity",),
                            seed=1).batch()
    assert torch.equal(plain[1].R, augmented[1].R) and not torch.equal(plain[0], augmented[0])


def test_bad_groups_and_a_missing_mask_are_refused() -> None:
    """An unknown group, or the destructive group without a mask, raise."""
    volume, _ = _volume()
    with pytest.raises(ValueError):
        SliceLoader(volume, SamplerConfig(), 2, 1, augment=("colour",))
    with pytest.raises(ValueError):
        SliceLoader(volume, SamplerConfig(), 2, 1, augment=("destructive",))
