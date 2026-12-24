"""Training samples: a few crops of one image plus its pooled thumbnail.

Every random choice is a function of (seed, sample position), and the position is a function
of the step. A resumed run therefore sees exactly the same data, with no random state to save.
The crop cache (spec stage 1) replaces `TileSamples` and keeps the same sample dictionary.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from ..pipeline import pool_coarse
from .pairs import Pair, load_pair


class TileSamples(Dataset):
    def __init__(self, pairs: list[Pair], crop: int, crops_per_image: int, seed: int):
        self.pairs, self.crop, self.count, self.seed = pairs, crop, crops_per_image, seed
        self._epoch, self._order = None, None

    def __getitem__(self, position: int) -> dict:
        epoch, i = divmod(position, len(self.pairs))
        if epoch != self._epoch:
            self._epoch = epoch
            self._order = np.random.default_rng([self.seed, epoch]).permutation(len(self.pairs))
        x, t = load_pair(self.pairs[self._order[i]])
        rng = np.random.default_rng([self.seed, 1, position])
        if rng.random() < 0.5:  # horizontal flip of the whole image, so context stays aligned
            x, t = x.flip(-1), t.flip(-1)
        height, width = x.shape[-2:]
        if min(height, width) < self.crop:
            raise ValueError(f"Image {height}x{width} is smaller than the {self.crop} crop")
        top = rng.integers(0, height - self.crop + 1, self.count)
        left = rng.integers(0, width - self.crop + 1, self.count)

        def crops(image):
            return torch.stack([image[:, a:a + self.crop, b:b + self.crop] for a, b in zip(top, left)])

        return {"coarse": pool_coarse(x[None])[0], "x": crops(x), "t": crops(t),
                "top": torch.from_numpy(top), "left": torch.from_numpy(left)}


class StepBatches:
    """Batch sampler yielding this rank's sample positions for each remaining step."""

    def __init__(self, batch: int, rank: int, world: int, start: int, steps: int):
        self.batch, self.rank, self.world, self.start, self.steps = batch, rank, world, start, steps

    def __iter__(self):
        for step in range(self.start, self.steps):
            first = (step * self.world + self.rank) * self.batch
            yield list(range(first, first + self.batch))

    def __len__(self):
        return self.steps - self.start


def collate(samples: list[dict]) -> dict:
    shapes = {tuple(s["coarse"].shape) for s in samples}
    if len(shapes) > 1:
        raise ValueError(f"Images in one batch differ in size: {shapes}. Set data.images_per_gpu=1.")
    return {key: torch.stack([s[key] for s in samples]) for key in samples[0]}
