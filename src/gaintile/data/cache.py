"""The crop cache (spec stage 1): training reads it in place of decoding full 4K images.

For every image of the train split it stores `data.cache_crops` random grid tiles, each as a
160 x 160 input crop (core plus the widest halo, reflected past the image) and a 128 x 128
target, the tile indices, and the coarse thumbnail. All of it is lossless. The thumbnail is
kept as the sum of each 8 x 8 block, because a rounded 8-bit average would change the base
output.

A cache is `index.json` plus a few shard files. Each image is one record: thumbnail, inputs
and targets, each stored as differences along the row, then compressed together.

    python -m gaintile.data.cache --config configs/base.yaml             # build
    python -m gaintile.data.cache --config configs/base.yaml --check 20  # compare with images
"""

import argparse
import json
import os
import zlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..config import Config, load_config
from ..geometry import POOL, TILE, crop_positions, gather, pool_coarse, tile_grid, valid_mask
from ..models.base import Base
from .pairs import Pair, load_pixels, load_split, load_stems
from .samples import ImageOrder

HALO = 16  # stored around each core: the paper refiner's; the probe reads the centre 144
INPUT = TILE + 2 * HALO
INDEX = "index.json"
_VERSION = 1


def _differences(array: np.ndarray) -> bytes:
    """Each value minus its left neighbour, wrapping around. Smooth images compress far better."""
    out = array.copy()
    out[..., 1:] = array[..., 1:] - array[..., :-1]
    return out.tobytes()


def _restore(data: bytes, offset: int, dtype, shape: tuple) -> tuple[np.ndarray, int]:
    """Undo `_differences` for the array at `offset`. Return it and the offset after it."""
    count = int(np.prod(shape))
    stored = np.frombuffer(data, dtype, count, offset).reshape(shape)
    return np.cumsum(stored, axis=-1, dtype=dtype), offset + count * stored.itemsize


def _block_sums(image: torch.Tensor) -> np.ndarray:
    """(3, H / 8, W / 8) sums of the bytes in each 8 x 8 block: `pool_coarse` without rounding."""
    c, height, width = image.shape
    if height % POOL or width % POOL:
        raise ValueError(f"Image size {(height, width)} is not divisible by {POOL}")
    blocks = image.numpy().reshape(c, height // POOL, POOL, width // POOL, POOL)
    return blocks.sum(axis=(2, 4), dtype=np.uint16)


class _Records(Dataset):
    """Decode one pair and cut its record. A dataset only so that workers can do it."""

    def __init__(self, pairs: list[Pair], crops: int, seed: int):
        self.pairs, self.crops, self.seed = pairs, crops, seed

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict:
        pair = self.pairs[i]
        x, t = load_pixels(pair.input), load_pixels(pair.target)
        if x.shape != t.shape:
            raise ValueError(f"{pair.stem}: input {tuple(x.shape)} and target {tuple(t.shape)} differ")
        height, width = x.shape[-2:]
        rows, cols = tile_grid(height, width)
        if self.crops > rows * cols:
            raise ValueError(f"data.cache_crops is {self.crops}, but {pair.stem} "
                             f"has only {rows * cols} tiles")
        rng = np.random.default_rng([self.seed, 2, i])
        tiles = torch.from_numpy(rng.choice(rows * cols, self.crops, replace=False))
        payload = b"".join(_differences(a) for a in (
            _block_sums(x), gather(x, tiles, HALO).numpy(), gather(t, tiles, 0).numpy()))
        return {"stem": pair.stem, "height": height, "width": width,
                "tiles": tiles.tolist(), "data": zlib.compress(payload, 1)}


def _unchanged(record):
    return record


def build(cfg: Config, workers: int | None = None) -> Path:
    """Write the cache of the train split to `data.cache`. Refuses to overwrite a finished one."""
    if not cfg.data.cache:
        raise ValueError("data.cache is empty: set the folder to write")
    out = Path(cfg.data.cache)
    if (out / INDEX).exists():
        raise FileExistsError(f"{out / INDEX} already exists; delete the folder to rebuild")
    pairs = load_split(cfg.data, "train")
    out.mkdir(parents=True, exist_ok=True)

    workers = os.cpu_count() if workers is None else workers
    records = iter(DataLoader(_Records(pairs, cfg.data.cache_crops, cfg.train.seed),
                              batch_size=None, num_workers=workers, collate_fn=_unchanged))
    images, total = [], 0
    for shard, members in enumerate(np.array_split(np.arange(len(pairs)),
                                                   min(cfg.data.cache_shards, len(pairs)))):
        name = f"shard-{shard:03d}.bin"
        with open(out / name, "wb") as handle:
            for _ in members:
                record = next(records)
                data = record.pop("data")
                images.append({**record, "shard": name, "offset": handle.tell(),
                               "length": len(data)})
                handle.write(data)
                total += len(data)
                if len(images) % 500 == 0 or len(images) == len(pairs):
                    print(f"{len(images)}/{len(pairs)} images, {total / 1e9:.2f} GB, projected "
                          f"{total / len(images) * len(pairs) / 1e9:.2f} GB", flush=True)

    index = {"version": _VERSION, "seed": cfg.train.seed, "tile": TILE, "halo": HALO,
             "crops_per_image": cfg.data.cache_crops, "images": images}
    partial = out / (INDEX + ".partial")
    partial.write_text(json.dumps(index))
    partial.replace(out / INDEX)  # the index appears only when every shard is complete
    return out


class CropCache:
    """Read access to a finished cache."""

    def __init__(self, folder: str):
        self.folder = Path(folder)
        if not (self.folder / INDEX).exists():
            raise FileNotFoundError(f"No crop cache in {folder}; build it with "
                                    "`python -m gaintile.data.cache`, or set data.cache to empty")
        index = json.loads((self.folder / INDEX).read_text())
        stored = index["version"], index["tile"], index["halo"]
        if stored != (_VERSION, TILE, HALO):
            raise ValueError(f"Cache in {folder} has (version, tile, halo) {stored}, "
                             f"this code reads {(_VERSION, TILE, HALO)}; rebuild it")
        self.images = index["images"]
        self.crops = index["crops_per_image"]
        self.stems = [image["stem"] for image in self.images]
        self.identity = {"seed": index["seed"], "crops": self.crops,
                         "images": zlib.crc32("\n".join(self.stems).encode())}

    def __len__(self):
        return len(self.images)

    def read(self, i: int) -> dict:
        """The stored arrays of image `i`: coarse block sums, inputs, targets, tiles, size."""
        image = self.images[i]
        with open(self.folder / image["shard"], "rb") as handle:  # per call: safe in workers
            handle.seek(image["offset"])
            data = zlib.decompress(handle.read(image["length"]))
        height, width = image["height"], image["width"]
        sums, end = _restore(data, 0, np.uint16, (3, height // POOL, width // POOL))
        inputs, end = _restore(data, end, np.uint8, (self.crops, 3, INPUT, INPUT))
        targets, _ = _restore(data, end, np.uint8, (self.crops, 3, TILE, TILE))
        return {"sums": sums, "inputs": torch.from_numpy(inputs),
                "targets": torch.from_numpy(targets), "tiles": torch.tensor(image["tiles"]),
                "height": height, "width": width}


def to_sample(record: dict, chosen: torch.Tensor, halo: int = 0, flip: bool = False) -> dict:
    """A training sample from the `chosen` crops of one record.

    `x` has `halo` pixels around each core. With no halo, `top` and `left` are the core
    origins, (K,). With a halo they are the positions of every row and column, (K, size),
    reflected like the pixels, so that the base output on `x` equals `gather` of the
    full-image base output. The base accepts both. `mask` is True on core pixels inside
    the image; `t` has reflected padding elsewhere.
    """
    height, width, tiles = record["height"], record["width"], record["tiles"][chosen]
    margin = HALO - halo
    x = record["inputs"][chosen][..., margin:INPUT - margin, margin:INPUT - margin]
    t = record["targets"][chosen]
    mask = valid_mask(height, width, tiles)
    coarse = torch.from_numpy(record["sums"].astype(np.float32)) / (POOL * POOL * 255)
    if halo:
        top, left = crop_positions(tiles, height, width, halo)
    else:
        cols = tile_grid(height, width)[1]
        top, left = tiles // cols * TILE, tiles % cols * TILE
    if flip:  # mirror the whole image, so context stays aligned
        x, t, mask, coarse = x.flip(-1), t.flip(-1), mask.flip(-1), coarse.flip(-1)
        left = (width - 1 - left).flip(-1) if halo else width - left - TILE
    return {"coarse": coarse, "x": x.float() / 255, "t": t.float() / 255,
            "top": top, "left": left, "mask": mask}


class CachedSamples(Dataset):
    """`TileSamples` read from the cache: a function of (seed, sample position) only.

    Each sample takes `crops_per_image` of an image's stored tiles.

    `flip=False` is for refiner training, which mirrors after computing y0. The sample is left
    unmirrored and also holds `flip` (whether to mirror it: the same draw that `flip=True`
    applies), `tiles` (K,) and the image `size` (height, width).
    """

    def __init__(self, cache: CropCache, stems: list[str], crops_per_image: int, seed: int,
                 halo: int = 0, flip: bool = True):
        if cache.stems != list(stems):
            raise ValueError(f"The cache in {cache.folder} was not built from this train split; "
                             "rebuild it")
        if crops_per_image > cache.crops:
            raise ValueError(f"data.crops_per_image is {crops_per_image}, but the cache holds "
                             f"{cache.crops} per image")
        if not 0 <= halo <= HALO:
            raise ValueError(f"halo must be between 0 and {HALO}, got {halo}")
        self.cache, self.count, self.seed = cache, crops_per_image, seed
        self.halo, self.flip = halo, flip
        self.image_at = ImageOrder(len(cache), seed)

    def __getitem__(self, position: int) -> dict:
        record = self.cache.read(self.image_at(position))
        rng = np.random.default_rng([self.seed, 1, position])
        flip = bool(rng.random() < 0.5)
        chosen = torch.from_numpy(rng.permutation(self.cache.crops)[:self.count])
        sample = to_sample(record, chosen, self.halo, flip and self.flip)
        if not self.flip:
            sample.update(flip=torch.tensor(flip), tiles=record["tiles"][chosen],
                          size=torch.tensor([record["height"], record["width"]]))
        return sample


@torch.no_grad()
def check(cfg: Config, images: int = 20) -> float:
    """Compare evenly spaced records with the original images.

    Stored pixels must be identical, and the base output on a cached crop must equal the same
    region of the full-image base. Return the largest output difference seen.
    """
    cache = CropCache(cfg.data.cache)
    pairs = {p.stem: p for p in load_split(cfg.data, "train")}
    torch.manual_seed(0)
    base = Base()
    torch.nn.init.normal_(base.head.weight, std=0.5)  # fresh weights would be the identity
    worst = 0.0
    chosen = np.linspace(0, len(cache) - 1, min(images, len(cache))).round().astype(int)
    for i in chosen:
        record, pair = cache.read(int(i)), pairs[cache.stems[i]]
        x, t = load_pixels(pair.input), load_pixels(pair.target)
        tiles = record["tiles"]
        if not (torch.equal(record["inputs"], gather(x, tiles, HALO))
                and torch.equal(record["targets"], gather(t, tiles, 0))
                and np.array_equal(record["sums"], _block_sums(x))):
            raise ValueError(f"{pair.stem}: the cache differs from the image")
        full_x = x.float() / 255
        origin = torch.zeros(1, 1, dtype=torch.long)
        full = base(pool_coarse(full_x[None]), full_x[None, None], origin, origin)[0, 0]
        sample = to_sample(record, torch.arange(cache.crops), halo=HALO)
        cached = base(*(sample[k][None] for k in ("coarse", "x", "top", "left")))[0]
        worst = max(worst, float((cached - gather(full, tiles, HALO)).abs().max()))
    if worst > 1e-5:
        raise ValueError(f"base output from the cache differs from the full image by {worst}")
    return worst


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build or check the crop cache")
    parser.add_argument("--config", required=True)
    parser.add_argument("--check", type=int, default=0, metavar="N",
                        help="compare N cached images with the originals instead of building")
    parser.add_argument("--workers", type=int, help="decoding processes; default: all cores")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.check:
        worst = check(cfg, args.check)
        print(f"pixels identical; largest base output difference {worst:.2e}")
    else:
        print(f"wrote {build(cfg, args.workers)}")


if __name__ == "__main__":
    main()
