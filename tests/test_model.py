"""Tests of model.py."""

import torch

from features import build_features
from model import PoseRegressor, load_model, predict_pose, save_model


def _net(channels: int = 1) -> PoseRegressor:
    """A network with random heads and FiLM, so every output depends on its inputs."""
    torch.manual_seed(0)
    net = PoseRegressor(channels, pretrained=False)
    for module in [net.rot_head[-1], net.trans_head[-1]] + [film.mlp[-1] for film in net.film.values()]:
        torch.nn.init.normal_(module.weight, std=0.05)
    return net.eval()


def test_a_new_network_predicts_the_mean_pose() -> None:
    """Zeroed last layers give zero rotation and the volume centre, and FiLM starts as the identity."""
    net = PoseRegressor(1, pretrained=False).eval()
    m, t = net(torch.rand(2, 1, 64, 64), torch.zeros(2))
    assert m.shape == (2, 3, 3) and t.shape == (2, 3) and m.abs().max() == 0 and t.abs().max() == 0
    y = torch.rand(1, 64, 4, 4)
    assert torch.equal(net.film["layer1"](y, torch.ones(1)), y)


def test_the_known_scale_changes_the_prediction() -> None:
    """The same slice at another scale gives another pose."""
    net = _net()
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        assert not torch.allclose(net(x, torch.zeros(1))[0], net(x, torch.ones(1))[0])


def test_save_load_and_predict(tmp_path) -> None:
    """A saved network reloads to the same predictions, which are rotations, whatever the batch size."""
    net = _net()
    save_model(tmp_path / "model.pt", net, {"features": "raw", "volume_shape": [30, 40, 50]})
    loaded, features, config = load_model(tmp_path / "model.pt", "cpu")
    slices = torch.rand(5, 1, 64, 64)
    a = predict_pose(net, build_features("raw", "cpu")[0], slices, (30, 40, 50), 1.5, batch_size=5)
    b = predict_pose(loaded, features, slices, tuple(config["volume_shape"]), 1.5, batch_size=2)
    assert torch.allclose(a.R, b.R, atol=1e-5) and torch.allclose(a.t, b.t, atol=1e-4)
    assert torch.allclose(torch.det(a.R), torch.ones(5), atol=1e-5) and torch.equal(a.s, torch.full((5,), 1.5))
