"""Multi-start SLSQP (Frolov et al., 2025): the Needles & Haystacks optimiser, run unchanged.

    python baselines/run_optim.py --run runs/case1 --pixel-size 0.1 --loss-name MI slices/*.png

Their solver starts SLSQP from 2048 random poses of the slice in the volume, resampled to their
128-voxel cube, and keeps the pose of lowest cost; the scale of the slice is given. Costs: their
MAE (as published), MSE and ZNCC, and the negative mutual information (MI). Writes poses.csv to
<run>/optim_<cost>/, as predict.py does. Their solver writes temporary files to /dev/shm and
/tmp/g_s_slice.
"""

import argparse
import os
import tempfile
import time
from collections.abc import Iterator

import numpy as np
import torch
from joblib import Parallel

import nh_losses
from common import add_slice_arguments, read_slices, write_results
from geometry import Pose
from nh_bridge import SAMPLER_ORIGIN, nh_scale, nh_to_pose, patch_to_slice, volume_to_cube
from nh_rs2v_baseline.optim.solve import solve_for_RT
from nh_rs2v_dataset.utils.sampling import sample_slice

SIZE = 128                  # their cube and slice side
PATCH = 256                 # the side of our slices
OPT_NAME = "scipy_SLSQP"    # their best optimiser
LOSS_NAME = "MAE"           # their published cost
POPULATION = 2048           # random starts per slice, as published
SEED = 0
BOUNDS = np.array([[-1.0, 1.0]] * 4 + [[0.0, 1.0]] * 3)   # their search box: a quaternion, then the centre in cube sides
GRID_FILE = "/tmp/g_s_slice"   # where their sampler caches its pixel grid
CRASH_RETRIES = 3              # solves again when a worker process died


def solve_slices(
    slices: np.ndarray,
    cube: np.ndarray,
    S: np.ndarray,
    seeds: list[int],
    *,
    opt_name: str = OPT_NAME,
    loss_name: str = LOSS_NAME,
    population: int = POPULATION,
    cpu_threads: int = -1,
    seed: int = SEED,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, float]]:
    """Run their multi-start optimiser on each slice in turn.

    Args:
        slices: ``(N, SIZE, SIZE)`` slices in their layout.
        cube: ``(SIZE, SIZE, SIZE)`` cube.
        S: ``(N, 2)`` lateral scale given to the solver, cube voxels per slice pixel.
        seeds: one seed per slice for its starts.
        opt_name: their optimiser.
        loss_name: their cost.
        population: random starts per slice.
        cpu_threads: worker processes; -1 is every core.
        seed: a seed shared by all slices.

    Yields:
        ``(n, R, T, seconds)``: the slice's index, their rotation, their cube translation and the solve time.
    """
    tempfile.tempdir = "/dev/shm"    # their per-slice files go to memory
    # Their sampler caches its grid in one file with no lock and no size in its name.
    # One serial read creates it before the workers race for it; then check its size.
    sample_slice(cube, np.eye(4), SIZE, inverted_A=True)
    if os.path.getsize(GRID_FILE) != 4 * SIZE * SIZE * 4:
        raise SystemExit(f"{GRID_FILE} was left by a run at another size; delete it and run again")

    parallel = Parallel(n_jobs=cpu_threads, max_nbytes=None, backend="loky", initializer=nh_losses.install)
    for n, row in enumerate(seeds):
        for _ in range(CRASH_RETRIES + 1):
            start = time.time()
            R, T = solve_for_RT(
                opt_name, loss_name, BOUNDS, slices[n], cube, S[n], SIZE, population, parallel,
                backend="numpy", rng=np.random.default_rng([seed, row]),
            )
            # On any exception, a worker that died included, their solver logs it and returns
            # its zero parameter vector: T exactly 0, the cube's corner. Solve again from the same starts.
            if np.any(T):
                break
            print(f"slice {row}: their solver returned its fallback pose; solving again", flush=True)
        else:
            raise RuntimeError(f"slice {row}: {CRASH_RETRIES + 1} attempts all returned the fallback pose")
        yield n, R, T, time.time() - start


def place(volume: torch.Tensor, slices: torch.Tensor, scale: float, seeds: list[int] | None = None,
          **options) -> Pose:
    """The poses of slices found by their solver.

    Args:
        volume: ``(D, H, W)`` volume in ``[0, 1]``.
        slices: ``(N, 1, PATCH, PATCH)`` slices in ``[0, 1]``.
        scale: voxels per slice pixel.
        seeds: seed of each slice's starts; ``0 .. N - 1`` by default.
        options: passed to `solve_slices`.

    Returns:
        ``N`` poses in voxels.
    """
    cube, frame = volume_to_cube(volume, SIZE)
    S = nh_scale(torch.full((len(slices),), float(scale)), frame, PATCH)
    theirs = patch_to_slice(slices, SIZE)[:, 0].numpy()
    seeds = list(range(len(slices))) if seeds is None else list(seeds)
    poses = []
    for n, R, T, seconds in solve_slices(theirs, cube.numpy(), S.double().numpy(), seeds, **options):
        poses.append(nh_to_pose(torch.from_numpy(R).float()[None], torch.from_numpy(T).float()[None],
                                S[n:n + 1], frame, PATCH, SAMPLER_ORIGIN))
        print(f"slice {n + 1}/{len(seeds)}: {seconds:.0f} s", flush=True)
    return Pose(*(torch.cat([getattr(p, f) for p in poses]) for f in "Rts"))


def main(argv: list[str] | None = None) -> None:
    """Read the slices, place them, write poses.csv."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_slice_arguments(parser)
    parser.add_argument("--loss-name", default=LOSS_NAME, help="MAE, MSE, ZNCC or MI (default: MAE)")
    parser.add_argument("--population", type=int, default=POPULATION, help="random starts per slice (default: 2048)")
    parser.add_argument("--cpu-threads", type=int, default=-1, help="worker processes (default: every core)")
    args = parser.parse_args(argv)
    volume, slices, scale, infos, image = read_slices(args)
    start = time.time()
    pose = place(volume, slices, scale, loss_name=args.loss_name, population=args.population,
                 cpu_threads=args.cpu_threads)
    path = write_results(args, f"optim_{args.loss_name.lower()}", infos, pose, image)
    print(f"{len(infos)} slices, {(time.time() - start) / len(infos):.0f} s each; wrote {path}")


if __name__ == "__main__":
    main()
