"""Tests of the LoFTR-S2V runner (run_loftr.py).

The test loads their released weights and runs on a GPU when one is visible; on
CPU it takes about a minute. Their refinement writes temporary files to
``/dev/shm`` and ``/tmp/g_s_slice``.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from nh_bridge import MATCHER_ORIGIN, SAMPLER_ORIGIN
from run_loftr import CKPT, load_matcher, place
from run_optim import SIZE
from test_run_optim import _problem


def test_place_runs_their_pipeline_and_names_the_origin() -> None:
    """Network, robust fit and refinement run end to end, and each result names its cube origin.

    The volume is random texture, so this checks the plumbing, not the accuracy.
    """
    if not Path(CKPT).exists():
        pytest.skip("released weights absent; run baselines/setup.sh --weights")
    tempfile.tempdir = "/dev/shm"
    model = load_matcher(CKPT, "cuda" if torch.cuda.is_available() else "cpu")
    slices, cube, _, _, S, _, _ = _problem(seed=9)
    for lo, origin in ((False, MATCHER_ORIGIN), (True, SAMPLER_ORIGIN)):
        R, T, named, matches = place(model, slices[0], cube, S[0].double().numpy(), lo=lo)
        assert named == origin
        assert matches >= 0
        assert R.shape == (3, 3) and abs(np.linalg.det(R) - 1) < 1e-5
        assert T.shape == (3,) and np.isfinite(T).all() and (np.abs(T) <= 2 * SIZE).all()
