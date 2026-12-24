"""The main seam: a full image goes in, a restoration comes out.

Today only the base exists, which is the spec's K = 0 case. The refiner ticket adds the
selection rule and budget arguments here, so evaluation code keeps the same result type.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .geometry import POOL


@dataclass
class Restoration:
    y0: torch.Tensor        # clipped base output, (1, 3, H, W)
    output: torch.Tensor    # clipped final output, (1, 3, H, W)
    selected: torch.Tensor  # indices of refined tiles
    scores: torch.Tensor | None = None


def pool_coarse(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2] % POOL or x.shape[-1] % POOL:
        raise ValueError(f"Image size {tuple(x.shape[-2:])} is not divisible by {POOL}")
    return F.avg_pool2d(x, POOL)


@torch.no_grad()
def restore(base, x: torch.Tensor) -> Restoration:
    """x: (1, 3, H, W) RGB in [0, 1]."""
    origin = torch.zeros(1, 1, dtype=torch.long, device=x.device)
    y0 = base(pool_coarse(x), x[:, None], origin, origin)[:, 0].clamp(0, 1)
    return Restoration(y0=y0, output=y0, selected=origin.new_empty(0))
