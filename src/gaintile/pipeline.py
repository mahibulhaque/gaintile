"""The main seam: a full image, a selection rule and a budget go in, a restoration comes out.

Without a budget only the base runs, which is the spec's K = 0 case.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .geometry import POOL, TILE, gather, taper_weights, tile_grid, write_back
from .selectors import Selector


@dataclass
class Restoration:
    y0: torch.Tensor        # clipped base output, (1, 3, H, W)
    output: torch.Tensor    # clipped final output, (1, 3, H, W)
    selected: torch.Tensor  # indices of refined tiles, highest score first
    scores: torch.Tensor | None = None  # one per tile, if a selector ran


def pool_coarse(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2] % POOL or x.shape[-1] % POOL:
        raise ValueError(f"Image size {tuple(x.shape[-2:])} is not divisible by {POOL}")
    return F.avg_pool2d(x, POOL)


@torch.no_grad()
def restore(base, x: torch.Tensor, refiner=None, selector: Selector | None = None,
            budget: float = 0.0, *, taper: int = 8, chunk_size: int = 32) -> Restoration:
    """Restore one image, refining the `round(budget * tiles)` best-scoring tiles.

    x: (1, 3, H, W) RGB in [0, 1]. budget: fraction of tiles, in [0, 1].
    taper: ramp length in pixels on internal tile edges. chunk_size: crops per refiner call.
    """
    if x.shape[0] != 1:
        raise ValueError(f"restore takes one image, got a batch of {x.shape[0]}")
    if not 0 <= budget <= 1:
        raise ValueError(f"budget must be between 0 and 1, got {budget}")
    if not 0 <= taper <= TILE // 2:
        raise ValueError(f"taper must be between 0 and {TILE // 2}, got {taper}")
    origin = torch.zeros(1, 1, dtype=torch.long, device=x.device)
    base_output = base(pool_coarse(x), x[:, None], origin, origin)[0, 0]  # unclipped
    y0 = base_output.clamp(0, 1)[None]
    selected, scores, output = origin.new_empty(0), None, y0

    height, width = x.shape[-2:]
    rows, cols = tile_grid(height, width)
    if selector is not None:
        scores = selector(x, base_output[None])
        if scores.shape != (rows * cols,):
            raise ValueError(f"selector returned {tuple(scores.shape)} scores "
                             f"for {rows * cols} tiles")
    k = round(budget * rows * cols)
    if k:
        if refiner is None or selector is None:
            raise ValueError("a budget needs both a refiner and a selector")
        selected = scores.argsort(descending=True, stable=True)[:k]
        # The refiner sees the unclipped base output, as it will in training.
        inputs = torch.cat([x[0], base_output])
        halo = refiner.halo
        residuals = torch.cat([
            refiner(gather(inputs, chunk, halo))[..., halo:halo + TILE, halo:halo + TILE]
            for chunk in selected.split(chunk_size)]).to(base_output.dtype)
        residuals = residuals * taper_weights(height, width, selected, taper)
        output = (base_output + write_back(residuals, selected, height, width)).clamp(0, 1)[None]
    return Restoration(y0=y0, output=output, selected=selected, scores=scores)
