"""Refiner: a local network that returns a residual for a crop (core plus halo).

The pipeline reads `halo` to size the crops and keeps only the core of the residual.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .base import WIDTH, ResidualBlock


class ProbeRefiner(nn.Module):
    """The tiny refiner that checks the pipeline cheaply."""

    halo = 8

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(6, WIDTH, 3, padding=1)
        self.blocks = nn.Sequential(ResidualBlock(), ResidualBlock())
        self.head = nn.Conv2d(WIDTH, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)  # fresh weights change nothing
        nn.init.zeros_(self.head.bias)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """crops: (K, 6, h, w), x and y0 concatenated. Returns the residual, (K, 3, h, w)."""
        return self.head(self.blocks(F.silu(self.stem(crops))))
