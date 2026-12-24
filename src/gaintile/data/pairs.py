"""Paired images and the saved split manifest.

The manifest lists image stems for the train, scorer and val splits. The test split is never
in it: it is the dataset's test folder, and only a final evaluation may open it.
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from ..config import DataConfig

_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class Pair(NamedTuple):
    stem: str
    input: Path
    target: Path


def _images(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    found = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in _EXTENSIONS:
            if path.stem in found:
                raise ValueError(f"Two images named {path.stem} in {folder}")
            found[path.stem] = path
    return found


def list_pairs(input_dir: Path, target_dir: Path) -> list[Pair]:
    """Match inputs to targets by file stem. Any unmatched file is an error."""
    inputs, targets = _images(input_dir), _images(target_dir)
    unmatched = sorted(set(inputs) ^ set(targets))
    if unmatched:
        raise ValueError(f"{len(unmatched)} unmatched images, e.g. {unmatched[:5]}")
    if not inputs:
        raise ValueError(f"No images in {input_dir}")
    return [Pair(stem, inputs[stem], targets[stem]) for stem in inputs]


def _shrink(sizes: dict[str, int], available: int) -> dict[str, int]:
    """Scale the split sizes down to `available` images, keeping their proportions."""
    exact = {name: size * available / sum(sizes.values()) for name, size in sizes.items()}
    shrunk = {name: int(value) for name, value in exact.items()}
    largest_remainders = sorted(sizes, key=lambda name: shrunk[name] - exact[name])
    for name in largest_remainders[:available - sum(shrunk.values())]:
        shrunk[name] += 1
    return shrunk


def make_splits(stems: list[str], sizes: dict[str, int], seed: int,
                groups: list[list[str]] | None = None, dropped: int = 0) -> dict:
    """Seeded random split that never divides a group.

    `groups` partitions `stems` into images that share a background (see `data.leakage`).
    Without it every image stands alone and the manifest is marked as not leakage-checked.
    `dropped` counts images removed for sharing a background with test; the sizes shrink
    proportionally when too few images remain because of them.
    """
    needed = sum(sizes.values())
    if needed > len(stems) + dropped:
        raise ValueError(f"Splits need {needed} images but only {len(stems) + dropped} exist")
    if needed > len(stems):
        sizes = _shrink(sizes, len(stems))
    checked = groups is not None
    groups = sorted(sorted(g) for g in (groups if checked else [[s] for s in stems]))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    names = list(sizes)
    splits = {name: [] for name in names}
    # Largest groups first, while there is still room for them; single images fill the rest.
    for members in sorted((groups[i] for i in order), key=len, reverse=True):
        room = np.array([sizes[name] - len(splits[name]) for name in names], dtype=float)
        if room.max() <= 0:
            break
        weights = np.where(room >= len(members), room, 0.0)
        pick = rng.choice(len(names), p=weights / weights.sum()) if weights.any() else room.argmax()
        splits[names[pick]] += members

    empty = [name for name in names if sizes[name] and not splits[name]]
    if empty:
        raise ValueError(f"No images left for splits {empty}; check the size of the largest group")
    # Validation reads the first images of its list, so group members must not sit together.
    splits = {name: [chosen[i] for i in rng.permutation(len(chosen))]
              for name, chosen in splits.items()}
    return {"seed": seed, "leakage_checked": checked, "splits": splits}


def load_stems(data: DataConfig, name: str) -> list[str]:
    """The image names of a manifest split, in manifest order. Opens no image folder."""
    return json.loads(Path(data.splits).read_text())["splits"][name]


def load_split(data: DataConfig, name: str) -> list[Pair]:
    root = Path(data.root)
    if name == "test":
        return list_pairs(root / data.test_input, root / data.test_target)
    stems = load_stems(data, name)
    by_stem = {p.stem: p for p in list_pairs(root / data.train_input, root / data.train_target)}
    missing = [s for s in stems if s not in by_stem]
    if missing:
        raise ValueError(f"{len(missing)} images in split '{name}' are missing, e.g. {missing[:5]}")
    return [by_stem[s] for s in stems]


def load_pixels(path: Path) -> torch.Tensor:
    """(3, H, W) RGB bytes, as stored."""
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"))
    return torch.from_numpy(array).permute(2, 0, 1)


def load_image(path: Path) -> torch.Tensor:
    """(3, H, W) RGB floats in [0, 1]."""
    return load_pixels(path).float() / 255


def load_pair(pair: Pair) -> tuple[torch.Tensor, torch.Tensor]:
    x, t = load_image(pair.input), load_image(pair.target)
    if x.shape != t.shape:
        raise ValueError(f"{pair.stem}: input {tuple(x.shape)} and target {tuple(t.shape)} differ")
    return x, t
