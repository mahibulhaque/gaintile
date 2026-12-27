"""Refiners: local networks that return a residual for a crop (core plus halo).

The pipeline reads `halo` to size the crops and keeps only the core of the residual. Both
sizes share that routing code; a config picks one with `refiner`.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..geometry import TILE
from .base import WIDTH, ResidualBlock

PAPER_WIDTH = 48
PAPER_BLOCKS = 16


def _zero(conv: nn.Conv2d) -> None:
    """Zero the last convolution, so fresh weights change nothing."""
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)


class ProbeRefiner(nn.Module):
    """The tiny refiner that checks the pipeline cheaply."""

    halo = 8

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(6, WIDTH, 3, padding=1)
        self.blocks = nn.Sequential(ResidualBlock(), ResidualBlock())
        self.head = nn.Conv2d(WIDTH, 3, 3, padding=1)
        _zero(self.head)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """crops: (K, 6, h, w), x and y0 concatenated. Returns the residual, (K, 3, h, w)."""
        return self.head(self.blocks(F.silu(self.stem(crops))))

    def full_frame(self, images: torch.Tensor) -> torch.Tensor:
        """One pass over whole images. The probe is fully local, so this is `forward`."""
        return self(images)


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of each pixel of an (N, C, H, W) map."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _simple_gate(x: torch.Tensor) -> torch.Tensor:
    """Split the channels in two halves and multiply them."""
    first, second = x.chunk(2, dim=1)
    return first * second


class NAFBlock(nn.Module):
    """The NAFNet block (Chen et al., ECCV 2022, arXiv 2204.04676), without dropout.

    A depthwise convolution with channel attention, then a feed-forward part, each with
    expansion 2 and added back through a per-channel scale that starts at zero.
    """

    def __init__(self, width: int):
        super().__init__()
        wide = 2 * width
        self.norm1 = LayerNorm2d(width, eps=1e-6)
        self.expand = nn.Conv2d(width, wide, 1)
        self.depthwise = nn.Conv2d(wide, wide, 3, padding=1, groups=wide)
        self.attention = nn.Conv2d(width, width, 1)
        self.project = nn.Conv2d(width, width, 1)
        self.norm2 = LayerNorm2d(width, eps=1e-6)
        self.feed_expand = nn.Conv2d(width, wide, 1)
        self.feed_project = nn.Conv2d(width, width, 1)
        self.scale1 = nn.Parameter(torch.zeros(1, width, 1, 1))
        self.scale2 = nn.Parameter(torch.zeros(1, width, 1, 1))

    def forward(self, x):
        y = _simple_gate(self.depthwise(self.expand(self.norm1(x))))
        y = y * self.attention(y.mean(dim=(2, 3), keepdim=True))
        x = x + self.project(y) * self.scale1
        y = _simple_gate(self.feed_expand(self.norm2(x)))
        return x + self.feed_project(y) * self.scale2


class PaperRefiner(nn.Module):
    """The 0.3M-parameter refiner behind the paper's results. Works at half resolution.

    Channel attention pools over the whole crop, so what it returns depends on the crop size.
    `forward` accepts only `crop` x `crop`, which keeps training and inference the same.
    """

    halo = 16
    crop = TILE + 2 * halo

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(6 * 4, PAPER_WIDTH, 3, padding=1)  # 4: pixels per unshuffled cell
        self.blocks = nn.Sequential(*[NAFBlock(PAPER_WIDTH) for _ in range(PAPER_BLOCKS)])
        self.head = nn.Conv2d(PAPER_WIDTH, 3 * 4, 3, padding=1)
        _zero(self.head)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """crops: (K, 6, crop, crop), x and y0 concatenated. Returns (K, 3, crop, crop)."""
        if crops.shape[-2:] != (self.crop, self.crop):
            raise ValueError(f"the paper refiner takes {self.crop} x {self.crop} crops, "
                             f"got {tuple(crops.shape[-2:])}")
        return self.full_frame(crops)

    def full_frame(self, images: torch.Tensor) -> torch.Tensor:
        """One pass over (N, 6, H, W) images of any even size, without the crop-size check.

        Attention then pools over far more than it saw in training. Only the full-frame
        reference (`pipeline.restore_full_frame`) calls this.
        """
        features = self.blocks(self.stem(F.pixel_unshuffle(images, 2)))
        return F.pixel_shuffle(self.head(features), 2)


_SIZES = {"probe": ProbeRefiner, "paper": PaperRefiner}  # config.REFINERS names them


def build_refiner(name: str) -> nn.Module:
    """A fresh refiner of the size a config names."""
    if name not in _SIZES:
        raise ValueError(f"refiner must be one of {tuple(_SIZES)}, got {name!r}")
    return _SIZES[name]()
