"""Exact, faster replacements for parts of LoFTR-S2V's training step. Edits no file of theirs.

`unfold_nd` gives the output of ``unfoldNd.unfoldNd`` with a copy in place of a
one-hot convolution, whose backward pass on the fine 3-D map takes most of a
training step. `install` sets the replacement on their fine preprocessing only, so
`run_loftr.py` keeps their code.
"""

import math
import types

import torch
import torch.nn.functional as F

import nh_upstream  # noqa: F401  -- before any import of their packages
import unfoldNd
from nh_rs2v_baseline.nn.loftr_modules import fine_preprocess_s2v


def _per_axis(value: int | tuple[int, ...], n_axes: int) -> tuple[int, ...]:
    """One value per spatial axis, as ``unfoldNd`` reads an int or a tuple.

    Args:
        value: an int for every axis, or one int per axis.
        n_axes: the number of spatial axes.

    Returns:
        A tuple of ``n_axes`` ints.
    """
    values = (value,) * n_axes if isinstance(value, int) else tuple(value)
    if len(values) != n_axes:
        raise ValueError(f"expected {n_axes} values, got {values}")
    return values


def unfold_nd(
    input: torch.Tensor,
    kernel_size: int | tuple[int, ...],
    dilation: int | tuple[int, ...] = 1,
    padding: int | tuple[int, ...] = 0,
    stride: int | tuple[int, ...] = 1,
) -> torch.Tensor:
    """The sliding blocks of a map, in the layout of ``unfoldNd.unfoldNd``, from a copy.

    Args:
        input: ``(N, C, *spatial)`` map with 1 to 3 spatial axes.
        kernel_size, padding, stride: an int, or one int per spatial axis.
        dilation: 1 only, as their calls use.

    Returns:
        ``(N, C * prod(kernel_size), L)``: channel first, then the offset in the
        block, both row-major; ``L`` block positions, row-major.
    """
    n_axes = input.dim() - 2
    if set(_per_axis(dilation, n_axes)) != {1}:
        raise NotImplementedError("unfold_nd supports dilation 1 only")
    kernel = _per_axis(kernel_size, n_axes)
    strides = _per_axis(stride, n_axes)
    pads = _per_axis(padding, n_axes)

    # F.pad lists the last axis first, each as (before, after); zeros, as the convolution pads.
    blocks = F.pad(input, [p for p in reversed(pads) for _ in range(2)])
    for axis, (size, step) in enumerate(zip(kernel, strides)):
        blocks = blocks.unfold(2 + axis, size, step)   # a view: (N, C, *positions, *offsets)
    positions = range(2, 2 + n_axes)
    offsets = range(2 + n_axes, 2 + 2 * n_axes)
    batch, channels = input.shape[:2]
    return blocks.permute(0, 1, *offsets, *positions).reshape(batch, channels * math.prod(kernel), -1)


_FAST_MODULE = types.SimpleNamespace(unfoldNd=unfold_nd)   # their module calls `unfoldNd.unfoldNd`


def install() -> None:
    """Make their fine preprocessing call `unfold_nd`, for training."""
    fine_preprocess_s2v.unfoldNd = _FAST_MODULE


def uninstall() -> None:
    """Make their fine preprocessing call ``unfoldNd.unfoldNd`` again."""
    fine_preprocess_s2v.unfoldNd = unfoldNd
