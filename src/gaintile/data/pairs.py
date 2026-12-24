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


def make_splits(stems: list[str], sizes: dict[str, int], seed: int) -> dict:
    """Seeded random split. It does NOT check for shared backgrounds (spec stage 1)."""
    needed = sum(sizes.values())
    if needed > len(stems):
        raise ValueError(f"Splits need {needed} images but only {len(stems)} exist")
    order = np.random.default_rng(seed).permutation(len(stems))
    shuffled = [sorted(stems)[i] for i in order]
    splits, start = {}, 0
    for name, size in sizes.items():
        splits[name] = shuffled[start:start + size]
        start += size
    return {"seed": seed, "leakage_checked": False, "splits": splits}


def load_split(data: DataConfig, name: str) -> list[Pair]:
    root = Path(data.root)
    if name == "test":
        return list_pairs(root / data.test_input, root / data.test_target)
    manifest = json.loads(Path(data.splits).read_text())
    by_stem = {p.stem: p for p in list_pairs(root / data.train_input, root / data.train_target)}
    missing = [s for s in manifest["splits"][name] if s not in by_stem]
    if missing:
        raise ValueError(f"{len(missing)} images in split '{name}' are missing, e.g. {missing[:5]}")
    return [by_stem[s] for s in manifest["splits"][name]]


def load_image(path: Path) -> torch.Tensor:
    """(3, H, W) RGB floats in [0, 1]."""
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"))
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255


def load_pair(pair: Pair) -> tuple[torch.Tensor, torch.Tensor]:
    x, t = load_image(pair.input), load_image(pair.target)
    if x.shape != t.shape:
        raise ValueError(f"{pair.stem}: input {tuple(x.shape)} and target {tuple(t.shape)} differ")
    return x, t
