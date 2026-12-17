"""Tests of the port of TF-Slim's Inception v3 (svrnet_inception.py).
"""

import importlib
import math

import torch

from svrnet_inception import InceptionV3Slim, avg_pool_same


def _convs(model: torch.nn.Module) -> list[torch.nn.Conv2d]:
    """Every conv of a model, in registration order."""
    return [module for module in model.modules() if isinstance(module, torch.nn.Conv2d)]


def test_conv_shapes_match_timm_in_order() -> None:
    """Every conv weight matches timm's Inception v3, whose layers follow the same TF topology."""
    ours = InceptionV3Slim(num_classes=9, in_chans=1)
    reference = importlib.import_module("timm.models.inception_v3").InceptionV3(num_classes=9, in_chans=1)
    ours_convs = _convs(ours)
    assert [c.weight.shape for c in ours_convs[:-1]] == [c.weight.shape for c in _convs(reference)]
    # Their logits are a 1x1 conv, timm's a linear layer of the same weights.
    assert ours_convs[-1].weight.shape[:2] == reference.fc.weight.shape


def test_no_norm_and_every_conv_has_a_zero_bias() -> None:
    """No arg scope means slim's defaults: no batch norm, a bias on every conv, zero at the start."""
    model = InceptionV3Slim(num_classes=9)
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    for conv in _convs(model):
        assert conv.bias is not None and torch.count_nonzero(conv.bias) == 0


def test_xavier_uniform_bounds() -> None:
    """Weights lie inside the Xavier-uniform limit sqrt(6 / (fan_in + fan_out)) and fill most of it."""
    for conv in _convs(InceptionV3Slim(num_classes=9))[:5]:
        out_ch, in_ch, kh, kw = conv.weight.shape
        limit = math.sqrt(6 / ((in_ch + out_ch) * kh * kw))
        assert conv.weight.abs().max() <= limit
        assert conv.weight.abs().max() > 0.9 * limit


def test_output_shape_at_224() -> None:
    """A 224 px slice reaches Mixed_7c at 5 x 5 and gives 9 outputs, as their resize feeds it."""
    model = InceptionV3Slim(num_classes=9).eval()
    images = torch.rand(2, 1, 224, 224)
    assert model.features(images).shape == (2, 2048, 5, 5)
    assert model(images).shape == (2, 9)


def test_branch_pool_leaves_padding_out() -> None:
    """TF's SAME average pool divides by the pixels inside the image, so a constant stays constant."""
    ones = torch.ones(1, 3, 6, 7)
    assert torch.allclose(avg_pool_same(ones), ones)


def test_dropout_only_in_training() -> None:
    """Dropout acts in training and not in eval mode, as their is_training flag does."""
    model = InceptionV3Slim(num_classes=9)
    images = torch.rand(2, 1, 224, 224)
    model.eval()
    assert torch.equal(model(images), model(images))
    model.train()
    assert not torch.equal(model(images), model(images))
