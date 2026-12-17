"""What the network sees of a slice: frozen 2-D anatomix features, MIND-SSC, or the raw intensities.

anatomix (Dey et al., 2025) is a U-Net trained to give the same features to the same
anatomy in any contrast; its 2-D weights are downloaded on first use.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

FEATURES = ("anatomix", "mind", "raw")
ANATOMIX_URL = "https://huggingface.co/neeldey/anatomix/resolve/main/anatomix-dev-vit-2d.pth"
STANDARDISE_EPS = 1e-3      # added to the per-pixel standard deviation of the 32 features


# The U-Net below is adapted from CUT (https://github.com/taesungp/contrastive-unpaired-translation),
# BSD licence; see licenses/CUT.txt.
class AnatomixUnet(nn.Module):
    """The 2-D anatomix U-Net, ``(B, 1, H, W) -> (B, 32, H, W)``; ``H`` and ``W`` multiples of 32.

    The order of the layers fixes the keys of the released weights.
    """

    def __init__(self, output_nc: int = 32, ngf: int = 32, num_downs: int = 5, norm_eps: float = 1e-2) -> None:
        super().__init__()
        self.output_channels = output_nc

        def conv(in_ch: int, out_ch: int) -> nn.Module:
            return nn.Conv2d(in_ch, out_ch, kernel_size=3, bias=False, padding="same", padding_mode="reflect")

        def block(in_ch: int, out_ch: int) -> list[nn.Module]:
            return [conv(in_ch, out_ch), nn.InstanceNorm2d(out_ch, eps=norm_eps, affine=True), nn.ReLU(inplace=True)]

        model = block(1, ngf)
        self.encoder_idx: list[int] = []        # layers whose output is a skip connection
        width = ngf
        for i in range(num_downs):
            mult = 1 if i == 0 else 2
            model += block(width, width * mult) + block(width * mult, width * mult)
            self.encoder_idx.append(len(model) - 1)
            model.append(nn.AvgPool2d(2))
            width *= mult
        model += block(width, width * 2) + block(width * 2, width * 2)
        self.decoder_idx: list[int] = []        # upsampling layers, after which the skip is joined
        mult = 2 ** num_downs
        for _ in range(num_downs):
            self.decoder_idx.append(len(model))
            model.append(nn.Upsample(scale_factor=2, mode="bilinear"))
            model += block(ngf * (mult + mult // 2), ngf * (mult // 2)) + block(ngf * (mult // 2), ngf * (mult // 2))
            mult //= 2
        model.append(conv(ngf * mult, output_nc))
        self.model = nn.Sequential(*model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Features at every pixel of ``x``."""
        skips = []
        for i, layer in enumerate(self.model):
            x = layer(x)
            if i in self.decoder_idx:
                x = torch.cat((skips.pop(), x), dim=1)
            if i in self.encoder_idx:
                skips.append(x)
        return x


class Anatomix(nn.Module):
    """Frozen anatomix features, standardised at each pixel across their 32 channels.

    Args:
        weights: path to the 2-D anatomix weights; ``None`` downloads them from `ANATOMIX_URL`.
    """

    output_channels = 32

    def __init__(self, weights: str | Path | None = None) -> None:
        super().__init__()
        if weights is None:
            try:
                state = torch.hub.load_state_dict_from_url(ANATOMIX_URL, map_location="cpu", weights_only=False)
            except OSError as error:
                raise RuntimeError(f"could not download the anatomix weights from {ANATOMIX_URL} ({error}); "
                                   "download them by hand and pass their path with --anatomix-weights") from error
        else:
            state = torch.load(weights, map_location="cpu", weights_only=False)
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}   # saved from a compiled model
        self.unet = AnatomixUnet()
        self.unet.load_state_dict(state)
        self.unet.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 1, H, W)`` slices to ``(B, 32, H, W)`` features."""
        features = self.unet(x).float()
        mean = features.mean(dim=1, keepdim=True)
        return (features - mean) / (features.std(dim=1, keepdim=True) + STANDARDISE_EPS)


class MIND(nn.Module):
    """The 4-channel 2-D MIND-SSC descriptor (Heinrich et al., 2013), in ``[0, 1]``.

    Args:
        radius: radius of the window the squared differences are averaged over.
        dilation: offset of the compared patches in pixels.
    """

    output_channels = 4

    def __init__(self, radius: int = 2, dilation: int = 4) -> None:
        super().__init__()
        self.radius, self.dilation = radius, dilation
        # The 4 pairs of face neighbours of the centre pixel that lie sqrt(2) apart, as one-hot 3x3 kernels.
        neighbours = torch.tensor([[0, 1], [1, 0], [1, 2], [2, 1]])
        distances = (neighbours[:, None, :] - neighbours[None, :, :]).square().sum(dim=-1)
        row, col = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
        pairs = (row > col) & (distances == 2)
        first = neighbours[:, None, :].expand(4, 4, 2)[pairs]
        second = neighbours[None, :, :].expand(4, 4, 2)[pairs]
        shift1, shift2 = torch.zeros(4, 1, 3, 3), torch.zeros(4, 1, 3, 3)
        channel = torch.arange(4)
        shift1[channel, 0, first[:, 0], first[:, 1]] = 1
        shift2[channel, 0, second[:, 0], second[:, 1]] = 1
        self.register_buffer("shift1", shift1, persistent=False)
        self.register_buffer("shift2", shift2, persistent=False)

    @torch.autocast("cuda", enabled=False)
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """``(B, 1, H, W)`` slices to ``(B, 4, H, W)`` descriptors."""
        shifted = F.pad(image, (self.dilation,) * 4, mode="replicate")
        difference = F.conv2d(shifted, self.shift1.to(image.dtype), dilation=self.dilation)
        difference -= F.conv2d(shifted, self.shift2.to(image.dtype), dilation=self.dilation)
        ssd = F.avg_pool2d(F.pad(difference.square(), (self.radius,) * 4, mode="replicate"),
                           2 * self.radius + 1, stride=1)
        mind = ssd - ssd.amin(dim=1, keepdim=True)
        variance = mind.mean(dim=1, keepdim=True)
        mean_variance = variance.mean().detach()
        lower = torch.maximum(mean_variance * 1e-3, torch.tensor(torch.finfo(image.dtype).eps, device=image.device))
        variance = torch.minimum(torch.maximum(variance, lower), torch.maximum(mean_variance * 1e3, lower))
        return torch.exp(-mind / variance)


def build_features(name: str, device: torch.device | str, weights: str | Path | None = None) -> tuple[nn.Module, int]:
    """The input transform of the network, and its channel count.

    Args:
        name: one of `FEATURES`.
        device: device to put it on.
        weights: local anatomix weights; ``None`` downloads them.

    Returns:
        ``(transform, channels)``; the transform maps ``(B, 1, H, W)`` slices to ``(B, channels, H, W)``.
    """
    if name == "anatomix":
        return Anatomix(weights).to(device), Anatomix.output_channels
    if name == "mind":
        return MIND().to(device), MIND.output_channels
    if name == "raw":
        return nn.Identity().to(device), 1
    raise ValueError(f"unknown features {name!r}; choose from {FEATURES}")
