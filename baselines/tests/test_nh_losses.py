"""Tests of mutual information as a cost of their optimiser (nh_losses.py).

Importing nh_losses installs its wrapper, which leaves their own costs unchanged. The
last test writes temporary files to ``/dev/shm`` and ``/tmp/g_s_slice``.
"""

import tempfile

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import nh_losses
from nh_bridge import SAMPLER_ORIGIN, nh_to_pose
from nh_losses import mutual_information
from nh_rs2v_baseline.optim import utils as nh_utils
from nh_rs2v_baseline.optim.refine import refine_RT
from nh_rs2v_dataset.utils.transforms import S2VTransform
from geometry import pixel_lattice, pose_error, pose_rms
from run_optim import BOUNDS, PATCH, SIZE
from test_run_optim import _problem


def _off_the_truth(seed: int) -> tuple:
    """A problem of `test_run_optim` and a start 5.4 deg and 4.1 cube voxels from its true parameters."""
    slices, cube, R, T, S, frame, pose = _problem(seed)
    truth, _ = S2VTransform.from_RTS(SIZE, R[0].double().numpy(), T[0].double().numpy(), S[0].double().numpy()).get_rigid_parametrization()
    start = truth.copy()
    start[:4] = (Rotation.from_rotvec(np.deg2rad([4.0, -3.0, 2.0])) * Rotation.from_quat(truth[:4])).as_quat(canonical=True)
    start[4:] = truth[4:] + np.array([3.0, -2.0, 2.0]) / SIZE
    return slices, cube, S, frame, pose, start


def test_mi_of_an_image_with_itself_is_its_entropy() -> None:
    """On the bin centres no pixel is split, so MI of an image with itself is its entropy: ln 32 here."""
    image = np.repeat(np.arange(32) / 31, 100)
    assert np.isclose(mutual_information(image, image), np.log(32), atol=1e-9)


def test_mi_is_unchanged_when_the_contrast_is_inverted() -> None:
    """MI sees a dependence, not its sign: inverting one image changes nothing. ZNCC flips its sign."""
    rng = np.random.default_rng(1)
    image = rng.random((128, 128))
    other = 0.7 * image + 0.3 * rng.random((128, 128))
    assert mutual_information(image, other) > 0.5                     # measured 0.98 nats
    assert np.isclose(mutual_information(image, other), mutual_information(image, 1 - other), atol=1e-12)


def test_their_costs_are_unchanged_and_mi_is_added() -> None:
    """Through the wrapper their 3 names give their values, and "MI" gives the negative MI as a NumPy float."""
    rng = np.random.default_rng(2)
    a, b = rng.random((64, 64)), rng.random((64, 64))
    for name in ("MAE", "MSE", "ZNCC"):
        assert nh_utils.sample_slice_loss(a, b, name) == nh_losses._THEIR_LOSS(a, b, name)
    cost = nh_utils.sample_slice_loss(a, b, "MI")
    assert isinstance(cost, np.float64) and cost == -mutual_information(a, b)


def test_the_mi_cost_is_smooth_at_their_step() -> None:
    """Through their reslice, the gradient at SLSQP's finite-difference step matches the one at 100 times it."""
    slices, cube, S, _, _, start = _off_the_truth(seed=6)

    def cost(params: np.ndarray) -> float:
        """Their cost on MI at one parameter vector."""
        return nh_utils.optim_loss(params, slices[0], cube, S[0].double().numpy(), SIZE, "MI")

    step = np.finfo(float).eps ** (1 / 3) * np.maximum(1.0, np.abs(start))   # scipy's 3-point step per parameter
    fine, wide = (np.array([(cost(start + e) - cost(start - e)) / (2 * e.sum()) for e in np.diag(k * step)]) for k in (1, 100))
    # Measured 0.27% to 0.50% apart over 3 seeds; hard bins give 95% to 150%.
    assert np.linalg.norm(fine - wide) < 0.05 * np.linalg.norm(wide)


def test_their_refinement_on_mi_reaches_the_true_pose() -> None:
    """From a start 5.4 deg and 4.1 cube voxels off, their SLSQP on MI returns to the truth."""
    slices, cube, S, frame, pose, start = _off_the_truth(seed=7)
    tempfile.tempdir = "/dev/shm"
    R_out, T_out = refine_RT(start, "scipy_SLSQP", "MI", BOUNDS, slices[0], cube, S[0].double().numpy(), SIZE, "numpy")
    back = nh_to_pose(torch.from_numpy(R_out).float()[None], torch.from_numpy(T_out).float()[None], S, frame, PATCH, SAMPLER_ORIGIN)
    # Measured 0.04 to 0.08 deg and 0.03 to 0.05 voxels over 3 seeds; MAE gives 0.03 to 0.06 deg and 0.00 voxels.
    assert float(pose_error(back, pose)[0]) < 0.5
    assert float(pose_rms(back, pose, pixel_lattice(PATCH, PATCH, torch.device("cpu")))) < 0.3
