"""Inception v3 as SVRnet's training script builds it: TF-Slim's `inception_v3` with no arg scope.

A port of ``tensorflow/contrib/slim/python/slim/nets/inception_v3.py`` at TensorFlow v1.13.1
(Apache License 2.0, see baselines/licenses/TensorFlow.txt); the line numbers below refer to it.
SVRnet's ``train_svrnet.py:168`` calls ``inception.inception_v3(image, num_classes=9)``
without ``inception_v3_arg_scope``, so every layer keeps slim's defaults: conv with a
bias and a ReLU, no batch norm, Xavier-uniform weights and zero biases. The aux head
(:582-613) is not built: its output never enters their loss, so it cannot change training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

DROPOUT_KEEP_PROB = 0.8   # inception_v3's default (:516)
LOGITS_POOL = (8, 8)      # the final pool before `_reduced_kernel_size_for_small_input` (:620)


class SlimConv(nn.Module):
    """``slim.conv2d`` at its defaults: conv with a bias, then ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int | tuple[int, int], stride: int = 1,
                 padding: str = "SAME", relu: bool = True) -> None:
        """Build one conv layer.

        Args:
            in_ch: input channels.
            out_ch: output channels.
            kernel: kernel size, one int or ``(kh, kw)``; odd sides only.
            stride: stride.
            padding: ``"SAME"`` or ``"VALID"``, as TF names them.
            relu: False for the logits layer (``activation_fn=None``).
        """
        super().__init__()
        kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
        if padding == "SAME":
            # TF pads SAME asymmetrically at stride 2; inception_v3 has no such layer.
            if stride != 1 or kh % 2 == 0 or kw % 2 == 0:
                raise ValueError("SAME padding is ported for stride 1 and odd kernels only")
            pad = ((kh - 1) // 2, (kw - 1) // 2)
        elif padding == "VALID":
            pad = (0, 0)
        else:
            raise ValueError(f"padding must be SAME or VALID, got {padding!r}")
        self.conv = nn.Conv2d(in_ch, out_ch, (kh, kw), stride=stride, padding=pad, bias=True)
        nn.init.xavier_uniform_(self.conv.weight)   # slim's xavier_initializer(), uniform
        nn.init.zeros_(self.conv.bias)              # slim's zeros_initializer()
        self.relu = relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the conv and, unless off, the ReLU.

        Args:
            x: ``(B, C, H, W)`` input.

        Returns:
            ``(B, out_ch, H', W')`` output.
        """
        x = self.conv(x)
        return F.relu(x) if self.relu else x


def avg_pool_same(x: torch.Tensor) -> torch.Tensor:
    """The branch pool of every mixed block: 3x3, stride 1, SAME, padding left out of the mean as TF does.

    Args:
        x: ``(B, C, H, W)`` input.

    Returns:
        ``(B, C, H, W)`` pooled input.
    """
    return F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)


def max_pool_valid(x: torch.Tensor) -> torch.Tensor:
    """slim's ``max_pool2d(net, [3, 3], stride=2)`` under VALID padding.

    Args:
        x: ``(B, C, H, W)`` input.

    Returns:
        ``(B, C, (H - 3) // 2 + 1, (W - 3) // 2 + 1)`` pooled input.
    """
    return F.max_pool2d(x, 3, stride=2)


class Mixed5(nn.Module):
    """Mixed_5b, 5c and 5d (:161-236): 1x1, 5x5, double 3x3 and pool branches."""

    def __init__(self, in_ch: int, pool_depth: int) -> None:
        """Build the block.

        Args:
            in_ch: input channels.
            pool_depth: output channels of the pool branch, 32 in 5b and 64 after.
        """
        super().__init__()
        self.branch_0 = SlimConv(in_ch, 64, 1)
        self.branch_1 = nn.Sequential(SlimConv(in_ch, 48, 1), SlimConv(48, 64, 5))
        self.branch_2 = nn.Sequential(SlimConv(in_ch, 64, 1), SlimConv(64, 96, 3), SlimConv(96, 96, 3))
        self.branch_3 = SlimConv(in_ch, pool_depth, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate the four branches on the channel axis.

        Args:
            x: ``(B, in_ch, H, W)`` input.

        Returns:
            ``(B, 224 + pool_depth, H, W)`` output.
        """
        return torch.cat([self.branch_0(x), self.branch_1(x), self.branch_2(x),
                          self.branch_3(avg_pool_same(x))], 1)


class Mixed6a(nn.Module):
    """Mixed_6a (:242-265): the first grid reduction, stride 2."""

    def __init__(self, in_ch: int) -> None:
        """Build the block.

        Args:
            in_ch: input channels.
        """
        super().__init__()
        self.branch_0 = SlimConv(in_ch, 384, 3, stride=2, padding="VALID")
        self.branch_1 = nn.Sequential(SlimConv(in_ch, 64, 1), SlimConv(64, 96, 3),
                                      SlimConv(96, 96, 3, stride=2, padding="VALID"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate the two conv branches and the max pool.

        Args:
            x: ``(B, in_ch, H, W)`` input.

        Returns:
            ``(B, 480 + in_ch, H', W')`` output.
        """
        return torch.cat([self.branch_0(x), self.branch_1(x), max_pool_valid(x)], 1)


class Mixed6(nn.Module):
    """Mixed_6b to 6e (:271-396): factorised 7x7 branches."""

    def __init__(self, in_ch: int, depth_7x7: int) -> None:
        """Build the block.

        Args:
            in_ch: input channels.
            depth_7x7: inner depth of the 7x7 branches: 128, 160, 160, 192.
        """
        super().__init__()
        d = depth_7x7
        self.branch_0 = SlimConv(in_ch, 192, 1)
        self.branch_1 = nn.Sequential(SlimConv(in_ch, d, 1), SlimConv(d, d, (1, 7)), SlimConv(d, 192, (7, 1)))
        self.branch_2 = nn.Sequential(
            SlimConv(in_ch, d, 1), SlimConv(d, d, (7, 1)), SlimConv(d, d, (1, 7)),
            SlimConv(d, d, (7, 1)), SlimConv(d, 192, (1, 7)),
        )
        self.branch_3 = SlimConv(in_ch, 192, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate the four branches on the channel axis.

        Args:
            x: ``(B, in_ch, H, W)`` input.

        Returns:
            ``(B, 768, H, W)`` output.
        """
        return torch.cat([self.branch_0(x), self.branch_1(x), self.branch_2(x),
                          self.branch_3(avg_pool_same(x))], 1)


class Mixed7a(nn.Module):
    """Mixed_7a (:402-429): the second grid reduction, stride 2."""

    def __init__(self, in_ch: int) -> None:
        """Build the block.

        Args:
            in_ch: input channels.
        """
        super().__init__()
        self.branch_0 = nn.Sequential(SlimConv(in_ch, 192, 1), SlimConv(192, 320, 3, stride=2, padding="VALID"))
        self.branch_1 = nn.Sequential(
            SlimConv(in_ch, 192, 1), SlimConv(192, 192, (1, 7)), SlimConv(192, 192, (7, 1)),
            SlimConv(192, 192, 3, stride=2, padding="VALID"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate the two conv branches and the max pool.

        Args:
            x: ``(B, in_ch, H, W)`` input.

        Returns:
            ``(B, 512 + in_ch, H', W')`` output.
        """
        return torch.cat([self.branch_0(x), self.branch_1(x), max_pool_valid(x)], 1)


class Mixed7(nn.Module):
    """Mixed_7b and 7c (:434-506): expanded 3x3 branches, each split into 1x3 and 3x1."""

    def __init__(self, in_ch: int) -> None:
        """Build the block.

        Args:
            in_ch: input channels.
        """
        super().__init__()
        self.branch_0 = SlimConv(in_ch, 320, 1)
        self.branch_1 = SlimConv(in_ch, 384, 1)
        self.branch_1_1x3 = SlimConv(384, 384, (1, 3))
        self.branch_1_3x1 = SlimConv(384, 384, (3, 1))
        self.branch_2 = nn.Sequential(SlimConv(in_ch, 448, 1), SlimConv(448, 384, 3))
        self.branch_2_1x3 = SlimConv(384, 384, (1, 3))
        self.branch_2_3x1 = SlimConv(384, 384, (3, 1))
        self.branch_3 = SlimConv(in_ch, 192, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate the four branches, the middle two split in two.

        Args:
            x: ``(B, in_ch, H, W)`` input.

        Returns:
            ``(B, 2048, H, W)`` output.
        """
        b1 = self.branch_1(x)
        b2 = self.branch_2(x)
        return torch.cat([
            self.branch_0(x),
            torch.cat([self.branch_1_1x3(b1), self.branch_1_3x1(b1)], 1),
            torch.cat([self.branch_2_1x3(b2), self.branch_2_3x1(b2)], 1),
            self.branch_3(avg_pool_same(x)),
        ], 1)


class InceptionV3Slim(nn.Module):
    """``inception_v3`` (:513-646) without its arg scope and without the aux head."""

    def __init__(self, num_classes: int, in_chans: int = 1, dropout_keep_prob: float = DROPOUT_KEEP_PROB) -> None:
        """Build the network.

        Args:
            num_classes: outputs of the logits layer; SVRnet's anchor points need 9.
            in_chans: input channels; their slices have 1.
            dropout_keep_prob: slim's keep probability before the logits.
        """
        super().__init__()
        # inception_v3_base (:35-510); depth(d) is d at depth_multiplier 1.
        self.Conv2d_1a_3x3 = SlimConv(in_chans, 32, 3, stride=2, padding="VALID")
        self.Conv2d_2a_3x3 = SlimConv(32, 32, 3, padding="VALID")
        self.Conv2d_2b_3x3 = SlimConv(32, 64, 3, padding="SAME")
        self.Conv2d_3b_1x1 = SlimConv(64, 80, 1, padding="VALID")
        self.Conv2d_4a_3x3 = SlimConv(80, 192, 3, padding="VALID")
        self.Mixed_5b = Mixed5(192, 32)
        self.Mixed_5c = Mixed5(256, 64)
        self.Mixed_5d = Mixed5(288, 64)
        self.Mixed_6a = Mixed6a(288)
        self.Mixed_6b = Mixed6(768, 128)
        self.Mixed_6c = Mixed6(768, 160)
        self.Mixed_6d = Mixed6(768, 160)
        self.Mixed_6e = Mixed6(768, 192)
        self.Mixed_7a = Mixed7a(768)
        self.Mixed_7b = Mixed7(1280)
        self.Mixed_7c = Mixed7(2048)
        # Logits (:618-639): pool, dropout, a 1x1 conv with no activation.
        self.Dropout_1b = nn.Dropout(1.0 - dropout_keep_prob)
        self.Conv2d_1c_1x1 = SlimConv(2048, num_classes, 1, relu=False)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Run ``inception_v3_base``: the stem and the 11 mixed blocks.

        Args:
            x: ``(B, in_chans, H, W)`` images.

        Returns:
            ``(B, 2048, H', W')`` Mixed_7c output; 5 x 5 at a 224 px input.
        """
        x = self.Conv2d_2b_3x3(self.Conv2d_2a_3x3(self.Conv2d_1a_3x3(x)))
        x = max_pool_valid(x)                                    # MaxPool_3a_3x3
        x = self.Conv2d_4a_3x3(self.Conv2d_3b_1x1(x))
        x = max_pool_valid(x)                                    # MaxPool_5a_3x3
        for block in (self.Mixed_5b, self.Mixed_5c, self.Mixed_5d, self.Mixed_6a, self.Mixed_6b,
                      self.Mixed_6c, self.Mixed_6d, self.Mixed_6e, self.Mixed_7a, self.Mixed_7b,
                      self.Mixed_7c):
            x = block(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the logits, squeezed as ``spatial_squeeze=True`` does.

        Args:
            x: ``(B, in_chans, H, W)`` images.

        Returns:
            ``(B, num_classes)`` logits.
        """
        x = self.features(x)
        # _reduced_kernel_size_for_small_input (:648): the pool shrinks to the map.
        kernel = (min(x.shape[-2], LOGITS_POOL[0]), min(x.shape[-1], LOGITS_POOL[1]))
        x = F.avg_pool2d(x, kernel)                              # AvgPool_1a, VALID
        x = self.Conv2d_1c_1x1(self.Dropout_1b(x))
        if x.shape[-2:] != (1, 1):
            raise ValueError(f"the logits map is {tuple(x.shape[-2:])}, not 1 x 1; the input is over 299 px")
        return x.flatten(1)
