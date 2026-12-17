"""The pose network: a ResNet-34 whose four stages are modulated by the known scale, and two heads.

The rotation head returns 9 unconstrained numbers; they are trained as a matrix and projected
onto the nearest rotation only at inference (Levinson et al., 2020). The centre head returns
the slice centre in the ``[-1, 1]`` frame of the volume.
"""

from pathlib import Path

import timm
import torch
import torch.nn as nn

from features import build_features
from geometry import Pose, normalised_to_voxel, svd_project

STAGES = ("layer1", "layer2", "layer3", "layer4")   # the ResNet stages modulated by the scale
HEAD_HIDDEN = 512                                   # hidden width of each head
FILM_HIDDEN = 64                                    # hidden width of each FiLM module


class FiLM(nn.Module):
    """``x * (1 + gain) + offset``, one gain and offset per channel from the log scale by an MLP.

    The last layer starts at zero, so the module starts as the identity.

    Args:
        channels: channels of the modulated feature map.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, FILM_HIDDEN), nn.GELU(), nn.Linear(FILM_HIDDEN, 2 * channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, log_s: torch.Tensor) -> torch.Tensor:
        """Modulate ``(B, C, H, W)`` features by ``(B,)`` log scales."""
        gain, offset = self.mlp(log_s.view(-1, 1).to(x.dtype)).chunk(2, dim=1)
        return x * (1 + gain)[:, :, None, None] + offset[:, :, None, None]


def _head(n_in: int, n_out: int) -> nn.Sequential:
    """A one-hidden-layer MLP whose last layer starts at zero."""
    head = nn.Sequential(nn.Linear(n_in, HEAD_HIDDEN), nn.GELU(), nn.Linear(HEAD_HIDDEN, n_out))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class PoseRegressor(nn.Module):
    """Predict the pose of a slice from its features and its known scale.

    Args:
        in_chans: input channels.
        pretrained: start the ResNet-34 from its ImageNet weights.
    """

    def __init__(self, in_chans: int, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model("resnet34", pretrained=pretrained, num_classes=0, in_chans=in_chans)
        widths = {info["module"]: info["num_chs"] for info in self.backbone.feature_info}
        self.film = nn.ModuleDict({stage: FiLM(widths[stage]) for stage in STAGES})
        self.rot_head = _head(self.backbone.num_features, 9)
        self.trans_head = _head(self.backbone.num_features, 3)

    def forward(self, x: torch.Tensor, log_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict ``(B, 3, 3)`` raw rotation matrices and ``(B, 3)`` centres in the ``[-1, 1]`` frame.

        Args:
            x: ``(B, in_chans, H, W)`` input.
            log_s: ``(B,)`` natural log of each slice's voxels per pixel.
        """
        b = self.backbone
        x = b.maxpool(b.act1(b.bn1(b.conv1(x))))
        for stage in STAGES:
            x = self.film[stage](getattr(b, stage)(x), log_s)
        features = b.forward_head(x)
        return self.rot_head(features).view(-1, 3, 3), self.trans_head(features)


def save_model(path: str | Path, net: PoseRegressor, config: dict) -> None:
    """Write the weights and the run's config (plain Python values) to ``path``."""
    torch.save({"state_dict": net.state_dict(), "config": config}, path)


def load_model(path: str | Path, device: torch.device | str,
               anatomix_weights: str | Path | None = None) -> tuple[PoseRegressor, nn.Module, dict]:
    """Rebuild a trained network and its input transform.

    Args:
        path: a ``model.pt`` written by `save_model`.
        device: device to build them on.
        anatomix_weights: local anatomix weights; ``None`` downloads them when needed.

    Returns:
        ``(net, features, config)``, the network in eval mode.
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    features, channels = build_features(ckpt["config"]["features"], device, anatomix_weights)
    net = PoseRegressor(channels, pretrained=False).to(device)
    net.load_state_dict(ckpt["state_dict"])
    return net.eval(), features, ckpt["config"]


@torch.no_grad()
def predict_pose(net: PoseRegressor, features: nn.Module, slices: torch.Tensor,
                 volume_shape: tuple[int, int, int], scale: float, batch_size: int = 32) -> Pose:
    """The network's poses for slices read at one known scale.

    Args:
        net: the network, in eval mode.
        features: its input transform.
        slices: ``(N, 1, S, S)`` slices on the network's device.
        volume_shape: ``(D, H, W)`` of the volume it was trained on.
        scale: voxels per slice pixel.
        batch_size: slices per forward pass.

    Returns:
        The poses in voxels, rotations projected onto the nearest rotation.
    """
    n = slices.shape[0]
    log_s = torch.full((n,), float(scale)).log().to(slices.device)
    rotations, centres = [], []
    for start in range(0, n, batch_size):
        part = slice(start, start + batch_size)
        m, t_norm = net(features(slices[part]), log_s[part])
        rotations.append(svd_project(m))
        centres.append(normalised_to_voxel(t_norm.view(-1, 3, 1, 1), volume_shape).view(-1, 3))
    return Pose(torch.cat(rotations), torch.cat(centres), torch.full((n,), float(scale), device=slices.device))
