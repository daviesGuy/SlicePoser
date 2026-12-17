"""Mutual information as a cost of the Needles & Haystacks optimiser. Edits no file of theirs.

Importing this module replaces `sample_slice_loss` in their `utils` module with a wrapper:
"MI" gives the negative mutual information, because their solver minimises, and every
other name goes to their function. Their cupy backend imports the function by name, so
it never sees the wrapper.
"""

import numpy as np

import nh_upstream  # noqa: F401  -- before any import of their packages
from nh_rs2v_baseline.optim import utils as nh_utils

MI_BINS = 32                                # bins per axis, as the refinement of SlicePoser
_THEIR_LOSS = nh_utils.sample_slice_loss


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    """Mutual information in nats of two images in [0, 1], from a linearly binned joint histogram.

    Args:
        a: intensities of one image, any shape.
        b: intensities of the other image, as many as ``a``.

    Returns:
        the mutual information, a NumPy float.
    """
    x, y = (np.ravel(v).astype(np.float64) * (MI_BINS - 1) for v in (a, b))
    i, j = (np.minimum(v.astype(np.int64), MI_BINS - 2) for v in (x, y))
    # Each pixel goes to its 2 nearest bins on each axis, in proportion to its distance from them.
    wx, wy = (1 - (x - i), x - i), (1 - (y - j), y - j)
    joint = sum(np.bincount((i + di) * MI_BINS + j + dj, wx[di] * wy[dj], MI_BINS ** 2)
                for di in (0, 1) for dj in (0, 1)).reshape(MI_BINS, MI_BINS) / x.size
    outer, seen = np.outer(joint.sum(1), joint.sum(0)), joint > 0
    return (joint[seen] * np.log(joint[seen] / outer[seen])).sum()


def sample_slice_loss(np_slice: np.ndarray, np_sampled_slice: np.ndarray, loss_name: str = "MSE") -> np.float64:
    """Their slice cost, with "MI" added as the negative mutual information.

    Args:
        np_slice: the slice in their layout, in [0, 1].
        np_sampled_slice: the cube resliced at a candidate pose, in [0, 1].
        loss_name: "MI", or one of their names.

    Returns:
        the cost, lower is better; a NumPy float, because one caller of theirs calls ``.astype`` on it.
    """
    if loss_name == "MI":
        return -mutual_information(np_slice, np_sampled_slice)
    return _THEIR_LOSS(np_slice, np_sampled_slice, loss_name)


def install() -> None:
    """Point their solver at `sample_slice_loss`: the import does it, and so does each worker process."""
    nh_utils.sample_slice_loss = sample_slice_loss


install()
