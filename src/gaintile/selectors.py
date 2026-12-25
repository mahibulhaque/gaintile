"""Selection rules. A selector takes `(x, y0)` and returns one score per tile, row-major.

`x` is the image, (1, 3, H, W), and `y0` the unclipped base output. The pipeline refines the
K highest-scoring tiles. Anything else a rule needs (the target, a scorer) it closes over.
"""

import zlib
from collections.abc import Callable

import torch

from .geometry import pool_coarse, tile_grid
from .models.base import Base
from .models.scorer import Scorer

Selector = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def random_selector(seed: int) -> Selector:
    """Random scores that depend only on the seed and the image, not on evaluation order."""

    def select(x, y0):
        rows, cols = tile_grid(*x.shape[-2:])
        sample = (x[..., ::16, ::16] * 255).round().byte().cpu().numpy().tobytes()
        # One 32-bit value: the CPU generator ignores the higher bits of a seed.
        generator = torch.Generator().manual_seed(zlib.crc32(sample, seed))
        return torch.rand(rows * cols, generator=generator).to(x.device)

    return select


def oracle_selector(gains: torch.Tensor) -> Selector:
    """Selection by true gain. `gains` holds one value per tile of the image being restored.

    Gains need the clean target and a pass over all tiles, see `gains.image_oracle`.
    """

    def select(x, y0):
        return gains.to(x.device)

    return select


def learned_selector(base: Base, scorer: Scorer) -> Selector:
    """The scorer's score for every tile. `base` must be the one the pipeline runs.

    A selector sees only `(x, y0)`, so the base trunk runs again here on the thumbnail.
    """

    def select(x, y0):
        local, pooled = base.features(pool_coarse(x))
        return scorer(scorer.tile_inputs(local, pooled, x))[0]

    return select
