"""Base: a tiny CNN on the 8x-pooled image predicting a smooth per-pixel gain and bias."""

import torch
import torch.nn.functional as F
from torch import nn

from ..geometry import sample_coarse

WIDTH = 24


class ResidualBlock(nn.Module):
    """Depthwise 3x3, SiLU, 1x1, plus the input. The probe refiner uses it too."""

    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(WIDTH, WIDTH, 3, padding=1, groups=WIDTH)
        self.pointwise = nn.Conv2d(WIDTH, WIDTH, 1)

    def forward(self, x):
        return x + self.pointwise(F.silu(self.depthwise(x)))


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, WIDTH, 3, padding=1)
        self.blocks = nn.Sequential(ResidualBlock(), ResidualBlock(), ResidualBlock())
        self.head = nn.Conv2d(2 * WIDTH, 6, 1)
        nn.init.zeros_(self.head.weight)  # fresh weights give the identity
        nn.init.zeros_(self.head.bias)

    def features(self, coarse):
        """Trunk features (B, 24, hc, wc) and global vector (B, 24, 1, 1); the scorer reuses both."""
        local = self.blocks(F.silu(self.stem(coarse)))
        return local, local.mean(dim=(2, 3), keepdim=True)

    def maps(self, coarse):
        """Gain and bias at coarse resolution, (B, 6, hc, wc)."""
        local, pooled = self.features(coarse)
        raw = self.head(torch.cat([local, pooled.expand_as(local)], dim=1)).float()
        raw_gain, raw_bias = raw.chunk(2, dim=1)
        return torch.cat([torch.exp(0.5 * torch.tanh(raw_gain)), 0.25 * torch.tanh(raw_bias)], dim=1)

    def forward(self, coarse, x, top, left):
        """Restore crops using whole-image context.

        coarse: (B, 3, hc, wc) pooled whole images. x: (B, K, 3, h, w) crops.
        top, left: (B, K) crop origins in the full image, or (B, K, h) and (B, K, w) positions
        of every row and column (see `geometry.sample_coarse`). Returns unclipped y0 like x.
        """
        b, k, _, h, w = x.shape
        maps = self.maps(coarse).repeat_interleave(k, dim=0)
        gain, bias = sample_coarse(maps, top.flatten(0, 1), left.flatten(0, 1), h, w).chunk(2, dim=1)
        return gain.reshape(x.shape) * x + bias.reshape(x.shape)
