"""Scorer: a small MLP giving one score per tile.

A tile's inputs are the base's trunk features pooled over the tile and the base's global
vector. With `coarse_stats` four full-resolution luminance statistics are appended, for thin
detail that the 8x pooling may erase. Padding never enters a tile's pooled values.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..config import SCORER_INPUTS
from ..geometry import POOL, TILE
from .base import WIDTH

HIDDEN = 24
STATS = 4


def _pool(maps: torch.Tensor, size: int) -> torch.Tensor:
    """Mean of each `size` x `size` cell; a partial last cell averages only what it holds."""
    return F.avg_pool2d(maps, size, ceil_mode=True, count_include_pad=False)


def tile_statistics(x: torch.Tensor) -> torch.Tensor:
    """(B, 4, rows, cols) luminance statistics of (B, 3, H, W) images, over valid pixels.

    In order: mean and maximum absolute Laplacian, then mean absolute horizontal and vertical
    differences. A difference belongs to the tile of its left or top pixel. The last column
    and row of the image have no right or lower neighbour, so they add no difference.
    """
    r, g, b = x.unbind(dim=1)
    y = (0.299 * r + 0.587 * g + 0.114 * b)[:, None]  # BT.601 weights
    kernel = y.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None]
    # Border pixels take mirrored neighbours, so the image edge is not read as detail.
    laplacian = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="reflect"), kernel).abs()
    return torch.cat([
        _pool(laplacian, TILE),
        F.max_pool2d(laplacian, TILE, ceil_mode=True),
        _pool(y.diff(dim=-1).abs(), TILE),
        _pool(y.diff(dim=-2).abs(), TILE)], dim=1)


class Scorer(nn.Module):
    def __init__(self, inputs: str = "coarse"):
        super().__init__()
        if inputs not in SCORER_INPUTS:
            raise ValueError(f"scorer inputs must be one of {SCORER_INPUTS}, got {inputs!r}")
        self.use_stats = inputs == "coarse_stats"
        width = 2 * WIDTH + (STATS if self.use_stats else 0)
        self.mlp = nn.Sequential(nn.Linear(width, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 1))

    def tile_inputs(self, local: torch.Tensor, pooled: torch.Tensor,
                    x: torch.Tensor) -> torch.Tensor:
        """(B, tiles, inputs), tiles row-major.

        local, pooled: what `Base.features` returns. x: the full images, (B, 3, H, W).
        """
        cells = _pool(local, TILE // POOL)
        parts = [cells, pooled.expand_as(cells)]
        if self.use_stats:
            parts.append(tile_statistics(x))
        return torch.cat(parts, dim=1).flatten(2).transpose(1, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """One score per tile: (..., inputs) to (...)."""
        return self.mlp(inputs)[..., 0]
