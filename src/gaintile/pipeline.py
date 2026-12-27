"""The main seam: a full image, a selection rule and a budget go in, a restoration comes out.

Without a budget only the base runs, which is the spec's K = 0 case.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .geometry import TILE, gather, pool_coarse, taper_weights, tile_grid, write_back
from .selectors import Selector


@dataclass
class Restoration:
    y0: torch.Tensor        # clipped base output, (1, 3, H, W)
    output: torch.Tensor    # clipped final output, (1, 3, H, W)
    selected: torch.Tensor  # indices of refined tiles, highest score first
    scores: torch.Tensor | None = None  # one per tile, if a selector ran


def _base_output(base, x: torch.Tensor) -> torch.Tensor:
    """The unclipped (3, H, W) base output for x (1, 3, H, W)."""
    origin = torch.zeros(1, 1, dtype=torch.long, device=x.device)
    return base(pool_coarse(x), x[:, None], origin, origin)[0, 0]


def top_tiles(scores: torch.Tensor, budget: float) -> torch.Tensor:
    """The indices of the `round(budget * tiles)` best-scoring tiles, highest score first."""
    return scores.argsort(descending=True, stable=True)[:round(budget * len(scores))]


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
    base_output = _base_output(base, x)  # unclipped
    y0 = base_output.clamp(0, 1)[None]
    selected, scores, output = x.new_empty(0, dtype=torch.long), None, y0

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
        selected = top_tiles(scores, budget)
        # The refiner sees the unclipped base output, as it will in training.
        inputs = torch.cat([x[0], base_output])
        halo = refiner.halo
        residuals = torch.cat([
            refiner(gather(inputs, chunk, halo))[..., halo:halo + TILE, halo:halo + TILE]
            for chunk in selected.split(chunk_size)]).to(base_output.dtype)
        residuals = residuals * taper_weights(height, width, selected, taper)
        output = (base_output + write_back(residuals, selected, height, width)).clamp(0, 1)[None]
    return Restoration(y0=y0, output=output, selected=selected, scores=scores)


@torch.no_grad()
def restore_full_frame(base, x: torch.Tensor, refiner) -> Restoration:
    """The dense reference without tiles: the base, then one refiner pass over the whole image.

    The image is reflect-padded by the refiner's halo, so its borders see the context that
    border tiles see in `restore`. There are no internal edges and so no taper.
    """
    if x.shape[0] != 1:
        raise ValueError(f"restore_full_frame takes one image, got a batch of {x.shape[0]}")
    base_output = _base_output(base, x)
    height, width = x.shape[-2:]
    halo = refiner.halo
    inputs = F.pad(torch.cat([x[0], base_output])[None], (halo,) * 4, mode="reflect")
    residual = refiner.full_frame(inputs)[0, :, halo:halo + height, halo:halo + width]
    rows, cols = tile_grid(height, width)
    return Restoration(
        y0=base_output.clamp(0, 1)[None],
        output=(base_output + residual.to(base_output.dtype)).clamp(0, 1)[None],
        selected=torch.arange(rows * cols, device=x.device))
