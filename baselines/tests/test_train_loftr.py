"""Tests of train_loftr.py; the tests that train load their released weights and need a GPU."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import nh_upstream  # noqa: F401  -- before any import of their packages
import loftr_fast
import train_loftr
from nh_bridge import MATCHER_ORIGIN, patch_to_slice, pose_to_nh, volume_to_cube
from nh_rs2v_baseline.lightning.model import PL_LoFTRS2V
from nh_rs2v_baseline.nn.config.default_s2v import get_cfg_defaults
from nh_rs2v_baseline.nn.utils.supervision_s2v import spvs_coarse_s2v
from nh_rs2v_dataset.utils.sampling import zero_mean_scale
from run_loftr import CKPT, load_matcher
from run_optim import PATCH, SIZE
from sampler import sample_slices
from test_loftr_fast import SHAPE, _worst_relative_gap
from test_nh_bridge import _blobs, _poses
from test_train_svrnet import _write_run

GPU = pytest.mark.skipif(not torch.cuda.is_available() or not Path(CKPT).exists(),
                         reason="needs a GPU and the released weights (baselines/setup.sh --weights)")
KNOBS = {"TRUE_BATCH": 2, "CKPT_STEPS": 2, "VAL_STEPS": 2, "LOG_STEPS": 1, "VAL_DRAWS": 2}


def _slices_and_maps(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A blob cube, ``n`` slices of it and their true maps, as `train_loftr.main` builds them."""
    volume = _blobs(SHAPE, seed=seed)
    cube, frame = volume_to_cube(volume, SIZE)
    pose = _poses(n, SHAPE, (0.5, 0.5), 5.0, seed=seed + 1)
    patches = sample_slices(volume, pose, PATCH)
    _, _, _, A = pose_to_nh(pose, frame, PATCH, MATCHER_ORIGIN)
    return cube, patch_to_slice(patches, SIZE), A


def test_scaling_equals_their_zero_mean_scale() -> None:
    """The slice and the cube are scaled as `run_loftr.place` scales them, by ``zero_mean_scale``."""
    cube, slices, _ = _slices_and_maps(1, seed=3)
    mean, divisor = train_loftr.scaling(cube)
    their_slice, their_cube = zero_mean_scale(slices[0, 0].numpy(), cube.numpy())
    np.testing.assert_allclose(((slices[0, 0] - mean) / divisor).numpy(), their_slice, atol=1e-6)
    np.testing.assert_allclose(((cube - mean) / divisor).numpy(), their_cube, atol=1e-6)


def test_learning_rate_follows_their_schedule() -> None:
    """From 0, up to the peak at the end of the warm-up, then halved at 3, 6, 9 and 12 of 14."""
    steps, peak = 1400, 1.0
    rates = [train_loftr.learning_rate(step, steps, peak) for step in range(steps)]
    assert rates[0] == 0.0
    assert rates[204] == pytest.approx(204 / (train_loftr.WARMUP * steps))
    assert rates[205] == rates[299] == peak                           # the warm-up ends at 204.9 steps
    assert [rates[k * 100] for k in (3, 6, 9, 12)] == [0.5, 0.25, 0.125, 0.0625]
    assert rates[-1] == 0.0625


def test_coarse_supervision_finds_matches() -> None:
    """Their coarse supervision finds true matches for every drawn slice."""
    cube, slices, A = _slices_and_maps(8, seed=5)
    for i in range(8):
        data = {"slice": slices[i:i + 1], "volume": cube[None, None], "A_gt": A[i:i + 1].float()}
        spvs_coarse_s2v(data, get_cfg_defaults())
        assert data["conf_matrix_gt"].sum() > 20, i


@GPU
def test_shared_volume_pass_keeps_the_gradients() -> None:
    """One 3-D backbone pass for 3 slices gives the loss and the gradients of 3 separate passes."""
    model = PL_LoFTRS2V(config=get_cfg_defaults(), size=SIZE, pretrained_weights=CKPT).train().cuda()
    cube, slices, A = _slices_and_maps(3, seed=3)
    mean, divisor = train_loftr.scaling(cube)
    cube_n = ((cube - mean) / divisor)[None, None].cuda()
    slices, A = ((slices - mean) / divisor).cuda(), A.float().cuda()

    def separate() -> tuple[float, dict]:
        total = 0.0
        for i in range(3):
            batch = {"problem_id": "draw", "slice": slices[i:i + 1], "volume": cube_n, "A_gt": A[i:i + 1]}
            model._trainval_inference(batch)
            (batch["loss"] / 3).backward()
            total += float(batch["loss"]) / 3
        return total

    allow_tf32 = torch.backends.cudnn.allow_tf32
    losses, grads = [], []
    try:
        torch.backends.cudnn.allow_tf32 = False      # compare in fp32, as test_loftr_fast does
        loftr_fast.install()
        for run in (separate, separate, lambda: float(train_loftr.group_step(model, cube_n, slices, A)["loss"])):
            torch.manual_seed(0)                      # their coarse matcher pads with random true matches
            model.zero_grad(set_to_none=True)
            losses.append(run())
            grads.append({name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None})
    finally:
        loftr_fast.uninstall()
        torch.backends.cudnn.allow_tf32 = allow_tf32
    assert "forward" not in vars(model.matcher.backbone_3d)       # the class's forward is back
    assert grads[2].keys() == grads[0].keys() and any("backbone_3d" in name for name in grads[2])
    gap, noise = _worst_relative_gap(grads[2], grads[0]), _worst_relative_gap(grads[1], grads[0])
    print(f"loss {losses[0]:.4f} and {losses[2]:.4f}; worst relative gradient gap {gap:.1e}, {noise:.1e} between two "
          f"separate runs")
    assert losses[2] == pytest.approx(losses[0], rel=1e-5)
    # Measured 3.9e-4, in the first 3-D convolutions: their weight gradients sum over 2 M voxels, and they move by
    # 2.3e-4 between two of cuDNN's algorithms on the same passes.
    assert gap < 1e-3


class _Stop(Exception):
    """Stands in for the scheduler's kill."""


def _train(monkeypatch, run: Path, name: str, *extra: str) -> list[dict]:
    """Run train_loftr.main with the small knobs, 4 steps of 2 slices; return the log rows."""
    for key, value in KNOBS.items():
        monkeypatch.setattr(train_loftr, key, value)
    train_loftr.main(["--run", str(run), "--fov", "256", "--samples", "8", "--out", str(run / name), *extra])
    return [json.loads(line) for line in (run / name / "log.jsonl").read_text().splitlines()]


@GPU
def test_resume_continues_the_same_run_and_final_loads(tmp_path, monkeypatch) -> None:
    """A run stopped after step 2 and resumed logs the steps of a straight run; `load_matcher` reads model.ckpt."""
    run = _write_run(tmp_path)
    straight = [row for row in _train(monkeypatch, run, "straight") if "loss" in row]

    group_step, calls = train_loftr.group_step, []
    def stop_at_step_3(*args):                    # a job killed after resume.pt is written at step 2
        calls.append(1)
        if len(calls) == 3:
            raise _Stop
        return group_step(*args)
    train_loftr.group_step = stop_at_step_3
    try:
        with pytest.raises(_Stop):
            _train(monkeypatch, run, "split")
    finally:
        train_loftr.group_step = group_step
    split = [row for row in _train(monkeypatch, run, "split", "--resume") if "loss" in row]

    assert [row["step"] for row in straight] == [row["step"] for row in split] == [1, 2, 3, 4]
    for a, b in zip(straight, split):
        assert a["lr"] == b["lr"]
        assert a["loss"] == pytest.approx(b["loss"], rel=1e-3), a["step"]   # a new draw moves it by 1e-1

    final = torch.load(run / "split" / "model.ckpt", map_location="cpu", weights_only=True)
    assert final["step"] == 4 and final["augment"] == []
    model = load_matcher(str(run / "split" / "model.ckpt"), "cpu")
    for key, value in model.matcher.state_dict().items():
        assert torch.equal(value, final["state_dict"][f"matcher.{key}"]), key
