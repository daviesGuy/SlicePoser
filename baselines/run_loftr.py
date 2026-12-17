"""LoFTR-S2V (Frolov et al., 2025): the Needles & Haystacks matching network, run unchanged.

    python baselines/run_loftr.py --run runs/case1 --pixel-size 0.1 slices/*.png

The network matches points of the slice to points of the volume, resampled to their 128-voxel
cube; their robust fit turns the matches into a pose and one pass of their optimiser refines it.
The scale of the slice is given. --ckpt takes weights fine-tuned by train_loftr.py; by default
their released weights. Writes poses.csv to <run>/loftr/, as predict.py does. Their refinement
writes temporary files to /dev/shm and /tmp/g_s_slice.
"""

import argparse
import tempfile
import time

import numpy as np
import pytorch_lightning as pl
import torch

import nh_upstream
from common import add_slice_arguments, read_slices, write_results
from geometry import Pose
from nh_bridge import MATCHER_ORIGIN, SAMPLER_ORIGIN, nh_scale, nh_to_pose, patch_to_slice, volume_to_cube
from nh_rs2v_baseline.lightning.model import PL_LoFTRS2V
from nh_rs2v_baseline.nn.config.default_s2v import get_cfg_defaults
from nh_rs2v_baseline.optim.refine import refine_RT
from nh_rs2v_dataset.utils.sampling import zero_mean_scale
from nh_rs2v_dataset.utils.transforms import S2VTransform
from run_optim import PATCH, SIZE

CKPT = str(nh_upstream.THIRD_PARTY / "weights" / "wacv_2025.ckpt")   # their released weights
ESTIMATOR = "GCRANSAC"       # their best robust fit
LO_OPT_NAME = "scipy_SLSQP"  # the optimiser of their refinement pass
LO_LOSS_NAME = "MAE"         # its cost, as published


def load_matcher(ckpt: str, device: str) -> PL_LoFTRS2V:
    """Build their network from their default config and load a checkpoint in their format.

    Args:
        ckpt: path to a checkpoint with a ``state_dict`` key.
        device: device to run on.

    Returns:
        Their module in eval mode on ``device``.
    """
    config = get_cfg_defaults()
    pl.seed_everything(config.TRAINER.SEED, workers=True)
    model = PL_LoFTRS2V(config=config, size=SIZE, pretrained_weights=ckpt)
    return model.eval().to(device)


@torch.no_grad()
def place(
    model: PL_LoFTRS2V,
    slice_: np.ndarray,
    cube: np.ndarray,
    S: np.ndarray,
    *,
    estimator: str = ESTIMATOR,
    lo: bool = True,
    lo_loss_name: str = LO_LOSS_NAME,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Place one slice in the cube with their network, their robust fit and their refinement.

    Args:
        model: from `load_matcher`.
        slice_: ``(SIZE, SIZE)`` slice in their layout.
        cube: ``(SIZE, SIZE, SIZE)`` cube.
        S: ``(2,)`` lateral scale given to the fit, cube voxels per slice pixel.
        estimator: their robust estimator.
        lo: run their refinement pass after the fit.
        lo_loss_name: the cost of that pass.

    Returns:
        ``(R, T, origin, matches)``: their rotation and cube translation, the cube
        origin they are expressed in, and the number of matches the network returned.
        Their inlier mask is not reported: GC-RANSAC returns it empty or full.
    """
    slice_n, cube_n = zero_mean_scale(slice_, cube)      # their input scaling: by the cube's mean and std
    device = next(model.parameters()).device
    batch = {
        "problem_id": "slice",
        "slice": torch.from_numpy(slice_n).float()[None, None].to(device),
        "volume": torch.from_numpy(cube_n).float()[None, None].to(device),
        "S_gt": torch.from_numpy(S).float()[None].to(device),
    }
    model.matcher(batch)
    model.match_and_compute_RT(batch, method=estimator)
    R, T = np.asarray(batch["R"], dtype=np.float64), np.asarray(batch["T"], dtype=np.float64)
    matches = int(batch["mkpts0_f"].shape[0])
    if not lo:
        return R, T, MATCHER_ORIGIN, matches

    # Their refinement reads the cube through their sampler, whose origin lies half a
    # voxel from the network's. Express the fit in the sampler's frame before it starts.
    start = S2VTransform.from_RTS(SIZE, R, T - (MATCHER_ORIGIN - SAMPLER_ORIGIN), S)
    params, bounds = start.get_rigid_parametrization()
    R, T = refine_RT(params, LO_OPT_NAME, lo_loss_name, bounds, slice_n, cube_n, S, SIZE, backend="numpy")
    return R, T, SAMPLER_ORIGIN, matches


def place_all(model: PL_LoFTRS2V, volume: torch.Tensor, slices: torch.Tensor, scale: float, **options) -> Pose:
    """The poses of slices placed by their network, fit and refinement.

    Args:
        model: from `load_matcher`.
        volume: ``(D, H, W)`` volume in ``[0, 1]``.
        slices: ``(N, 1, PATCH, PATCH)`` slices in ``[0, 1]``.
        scale: voxels per slice pixel.
        options: passed to `place`.

    Returns:
        ``N`` poses in voxels.
    """
    tempfile.tempdir = "/dev/shm"    # their refinement's per-slice files go to memory
    cube, frame = volume_to_cube(volume, SIZE)
    S = nh_scale(torch.full((len(slices),), float(scale)), frame, PATCH)
    theirs, cube_np, S_np = patch_to_slice(slices, SIZE)[:, 0].numpy(), cube.numpy(), S.double().numpy()
    poses = []
    for n in range(len(slices)):
        R, T, origin, matches = place(model, theirs[n], cube_np, S_np[n], **options)
        poses.append(nh_to_pose(torch.from_numpy(R).float()[None], torch.from_numpy(T).float()[None],
                                S[n:n + 1], frame, PATCH, origin))
        print(f"slice {n + 1}/{len(slices)}: {matches} matches", flush=True)
    return Pose(*(torch.cat([getattr(p, f) for p in poses]) for f in "Rts"))


def main(argv: list[str] | None = None) -> None:
    """Read the slices, place them, write poses.csv."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_slice_arguments(parser)
    parser.add_argument("--ckpt", default=CKPT, help="weights in their format (default: their released weights)")
    args = parser.parse_args(argv)
    torch.set_float32_matmul_precision("high")   # as their example sets it
    model = load_matcher(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    volume, slices, scale, infos, image = read_slices(args)
    start = time.time()
    pose = place_all(model, volume, slices, scale)
    path = write_results(args, "loftr", infos, pose, image)
    print(f"{len(infos)} slices, {(time.time() - start) / len(infos):.1f} s each; wrote {path}")


if __name__ == "__main__":
    main()
