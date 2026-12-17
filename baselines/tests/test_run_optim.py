"""Tests of run_optim.py.

Both tests run their optimiser, which writes temporary files to ``/dev/shm`` and
``/tmp/g_s_slice``. The second starts 2 worker processes and takes about 20 s.
"""

import tempfile

import numpy as np
import torch

import nh_upstream  # noqa: F401  -- before any import of their packages
import run_optim
from nh_bridge import SAMPLER_ORIGIN, nh_to_pose, patch_to_slice, pose_to_nh, volume_to_cube
from nh_rs2v_baseline.optim.refine import refine_RT
from nh_rs2v_dataset.utils.transforms import S2VTransform
from geometry import pixel_lattice, pose_error, pose_rms
from run_optim import BOUNDS, PATCH, SIZE, solve_slices
from sampler import sample_slices
from test_nh_bridge import _blobs, _poses

SHAPE = (90, 120, 100)


def _problem(seed: int) -> tuple:
    """One same-contrast problem in their format: slice, cube, R, T, S, and what converts back."""
    volume = _blobs(SHAPE, seed)
    cube, frame = volume_to_cube(volume, SIZE)
    pose = _poses(1, SHAPE, (0.5, 0.5), 5.0, seed + 1)             # the patch spans the volume
    patches = sample_slices(volume, pose, PATCH)
    R, T, S, _ = pose_to_nh(pose, frame, PATCH, SAMPLER_ORIGIN)
    return patch_to_slice(patches, SIZE)[:, 0].numpy(), cube.numpy(), R, T, S, frame, pose


def test_their_refinement_keeps_the_true_pose() -> None:
    """Started at the truth, their local optimiser stays there: the truth is a minimum of their cost."""
    slices, cube, R, T, S, frame, pose = _problem(seed=6)
    start = S2VTransform.from_RTS(SIZE, R[0].double().numpy(), T[0].double().numpy(), S[0].double().numpy())
    params, _ = start.get_rigid_parametrization()
    tempfile.tempdir = "/dev/shm"
    R_out, T_out = refine_RT(params, "scipy_SLSQP", "MAE", BOUNDS, slices[0], cube, S[0].double().numpy(), SIZE, "numpy")
    back = nh_to_pose(torch.from_numpy(R_out).float()[None], torch.from_numpy(T_out).float()[None], S, frame, PATCH, SAMPLER_ORIGIN)
    assert float(pose_error(back, pose)[0]) < 0.2
    # Measured 0.001 voxels. The wrong cube origin would read 0.8, so 0.2 separates the two.
    assert float(pose_rms(back, pose, pixel_lattice(PATCH, PATCH, torch.device("cpu")))) < 0.2


def test_solve_slices_solves_again_after_the_fallback() -> None:
    """A slice whose solve returns their zero fallback is solved again; the second answer is yielded."""
    slices, cube, _, _, S, _, _ = _problem(seed=8)
    answers = [(np.eye(3), np.zeros(3)), (np.eye(3), np.full(3, 64.0))]
    real = run_optim.solve_for_RT
    run_optim.solve_for_RT = lambda *args, **kwargs: answers.pop(0)
    try:
        out = list(solve_slices(slices, cube, S.double().numpy(), [0], population=8, cpu_threads=1))
    finally:
        run_optim.solve_for_RT = real
    assert len(out) == 1 and not answers
    assert (out[0][2] == 64.0).all()


def test_solve_slices_runs_their_solver_in_workers() -> None:
    """The worker processes import their code, get our MI, and return a rotation and a centre inside the cube."""
    slices, cube, _, _, S, _, _ = _problem(seed=8)
    out = list(solve_slices(slices, cube, S.double().numpy(), [0], loss_name="MI", population=8, cpu_threads=2))
    assert len(out) == 1
    row, R, T, seconds = out[0]
    assert row == 0 and seconds > 0
    assert R.shape == (3, 3) and abs(np.linalg.det(R) - 1) < 1e-6
    assert T.shape == (3,) and (T >= 0).all() and (T <= SIZE).all()
