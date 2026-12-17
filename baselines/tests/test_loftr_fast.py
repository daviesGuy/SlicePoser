"""Tests of the exact unfold replacement (loftr_fast.py).

The matcher test loads their released weights and needs a GPU: it runs their
training step, forward and backward, 3 times.
"""

from pathlib import Path

import pytest
import torch
import unfoldNd

import nh_upstream  # noqa: F401  -- before any import of their packages
import loftr_fast
from nh_bridge import MATCHER_ORIGIN, patch_to_slice, pose_to_nh, volume_to_cube
from nh_rs2v_baseline.lightning.model import PL_LoFTRS2V
from nh_rs2v_baseline.nn.config.default_s2v import get_cfg_defaults, lower_config
from nh_rs2v_baseline.nn.loftr_modules import fine_preprocess_s2v
from nh_rs2v_dataset.utils.sampling import zero_mean_scale
from run_loftr import CKPT
from run_optim import PATCH, SIZE
from sampler import sample_slices
from test_nh_bridge import _blobs, _poses

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SHAPE = (90, 120, 100)


def _unfold_and_grad(unfold, x: torch.Tensor, kernel: tuple[int, ...], upstream: torch.Tensor) -> tuple:
    """One unfold at their fine-preprocessing settings, and the input gradient for ``upstream``."""
    x = x.clone().requires_grad_(True)
    out = unfold(x, kernel_size=kernel, stride=4, padding=2)
    (grad,) = torch.autograd.grad(out, x, upstream)
    return out.detach(), grad


def test_unfold_nd_equals_unfoldnd_at_the_real_shapes() -> None:
    """On the 64² and 64³ fine maps, the output and the input gradient equal ``unfoldNd.unfoldNd``'s."""
    generator = torch.Generator().manual_seed(0)
    for shape, kernel in (((1, 128, 64, 64), (5, 5)), ((1, 128, 64, 64, 64), (5, 5, 5))):
        x = torch.randn(shape, generator=generator).to(DEVICE)
        upstream = torch.randn(1, 128 * 5 ** len(kernel), 16 ** len(kernel), generator=generator).to(DEVICE)
        out_ref, grad_ref = _unfold_and_grad(unfoldNd.unfoldNd, x, kernel, upstream)
        out_fast, grad_fast = _unfold_and_grad(loftr_fast.unfold_nd, x, kernel, upstream)
        print(f"{len(kernel)}-D: output max |diff| {(out_fast - out_ref).abs().max():.2e}, "
              f"gradient max |diff| {(grad_fast - grad_ref).abs().max():.2e}")
        assert out_fast.shape == out_ref.shape == upstream.shape
        torch.testing.assert_close(out_fast, out_ref)
        # A voxel can lie in up to 2 windows per axis; the two codes sum those in a different order.
        torch.testing.assert_close(grad_fast, grad_ref)


def test_install_and_uninstall_switch_their_call() -> None:
    """`install` points their fine preprocessing at `unfold_nd`; `uninstall` points it back."""
    try:
        loftr_fast.install()
        assert fine_preprocess_s2v.unfoldNd.unfoldNd is loftr_fast.unfold_nd
    finally:
        loftr_fast.uninstall()
    assert fine_preprocess_s2v.unfoldNd.unfoldNd is unfoldNd.unfoldNd


def test_no_coarse_match_still_returns_empty_windows() -> None:
    """With no coarse match, their fine preprocessing still returns empty windows of the right width."""
    module = fine_preprocess_s2v.FinePreprocessS2V(lower_config(get_cfg_defaults())["loftr"])
    no_match = torch.empty(0, dtype=torch.long)
    data = {"hw0_f": (64, 64), "hw0_c": (16, 16), "b_ids": no_match, "i_ids": no_match, "j_ids": no_match}
    try:
        loftr_fast.install()
        windows_2d, windows_3d = module(torch.randn(1, 128, 8, 8), torch.randn(1, 128, 8, 8, 8),
                                        torch.randn(1, 4, 256), torch.randn(1, 8, 256), data)
    finally:
        loftr_fast.uninstall()
    assert windows_2d.shape == (0, 25, 128)
    assert windows_3d.shape == (0, 125, 128)


def _matcher_step(model: PL_LoFTRS2V, batch: dict, seed: int) -> tuple[dict, dict]:
    """Their training forward and backward from one seed: the matches and the loss, then the gradients."""
    torch.manual_seed(seed)                # their coarse matcher pads with random ground-truth matches
    model.zero_grad(set_to_none=True)
    batch = dict(batch)                    # their step writes its outputs into the batch
    model._trainval_inference(batch)
    batch["loss"].backward()
    outputs = {key: batch[key].detach().clone() for key in ("mkpts0_f", "mkpts1_f", "mconf", "loss")}
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return outputs, grads


def _worst_relative_gap(grads: dict, reference: dict) -> float:
    """The largest ``|g - g_ref| / |g_ref|`` over the parameters, norms over each parameter."""
    return max(float((grads[name] - ref).norm() / ref.norm().clamp(min=1e-30)) for name, ref in reference.items())


def test_install_keeps_their_training_step() -> None:
    """From the released weights, the matches, the loss and the gradients do not change with `install`."""
    if not Path(CKPT).exists():
        pytest.skip("released weights absent; run baselines/setup.sh --weights")
    if DEVICE == "cpu":
        pytest.skip("their training step needs a GPU here")
    model = PL_LoFTRS2V(config=get_cfg_defaults(), size=SIZE, pretrained_weights=CKPT).train().to(DEVICE)
    volume = _blobs(SHAPE, seed=3)
    cube, frame = volume_to_cube(volume, SIZE)
    pose = _poses(1, SHAPE, (0.5, 0.5), 5.0, seed=4)
    patches = sample_slices(volume, pose, PATCH)
    _, _, S, A = pose_to_nh(pose, frame, PATCH, MATCHER_ORIGIN)   # their supervision works in the network's frame
    slice_n, cube_n = zero_mean_scale(patch_to_slice(patches, SIZE)[0, 0].numpy(), cube.numpy())
    batch = {"problem_id": "draw",
             "slice": torch.from_numpy(slice_n).float()[None, None].to(DEVICE),
             "volume": torch.from_numpy(cube_n).float()[None, None].to(DEVICE),
             "A_gt": A.float().to(DEVICE), "S_gt": S.float().to(DEVICE)}

    # cuDNN's default TF32 rounds to 2^-11, and a rounding-level change in one input moves the conv
    # gradients by 1e-3 (measured). Compare in full fp32 so the check sees the unfold, not TF32.
    allow_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        loftr_fast.uninstall()
        ref_outputs, ref_grads = _matcher_step(model, batch, seed=0)
        _, again_grads = _matcher_step(model, batch, seed=0)      # the run-to-run noise of their own step
        loftr_fast.install()
        fast_outputs, fast_grads = _matcher_step(model, batch, seed=0)
    finally:
        loftr_fast.uninstall()
        torch.backends.cudnn.allow_tf32 = allow_tf32

    assert ref_outputs["mkpts0_f"].shape[0] > 0                   # the fine stage ran
    for key, ref in ref_outputs.items():
        torch.testing.assert_close(fast_outputs[key], ref)
    assert fast_grads.keys() == ref_grads.keys()
    gap, noise = _worst_relative_gap(fast_grads, ref_grads), _worst_relative_gap(again_grads, ref_grads)
    print(f"{ref_outputs['mkpts0_f'].shape[0]} matches, loss {float(ref_outputs['loss']):.4f}; worst relative "
          f"gradient gap {gap:.1e} with install, {noise:.1e} between two runs of their code")
    assert gap < 1e-5                      # measured 2.8e-6, and 3.7e-6 between two runs of their code
