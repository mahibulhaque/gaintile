"""Find pairs that share a clean background, and split so each background stays in one place.

Only the clean targets are compared, as small grayscale thumbnails. The score of two targets
is the correlation of their thumbnails, the better of as-is and mirrored, so a change of
brightness or contrast does not hide a match. Identical decoded pixels always match.
A crop, zoom or shift of the same scene is NOT found.

Test targets are read here only to decide which training images to drop.
"""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from ..config import DataConfig
from .pairs import list_pairs, make_splits

THUMBNAIL = (64, 36)  # width, height
_BLOCK = 1000  # thumbnails compared against all others at once
METHOD = (f"correlation of {THUMBNAIL[0]}x{THUMBNAIL[1]} grayscale target thumbnails, "
          "as-is or mirrored, or identical pixels; connected components")


class Scan(NamedTuple):
    """One entry per clean target, training images first."""
    splits: np.ndarray  # "train" or "test"
    stems: np.ndarray
    paths: list[Path]
    digests: np.ndarray  # of the decoded pixels
    thumbnails: np.ndarray  # (N, height, width) uint8


class Match(NamedTuple):
    a: int  # index into the scan, a < b
    b: int
    similarity: float


def _signature(path: Path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    digest = hashlib.sha256(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest()
    return digest, np.asarray(rgb.convert("L").resize(THUMBNAIL, Image.BOX))


def scan(data: DataConfig, cache: Path | None = None) -> Scan:
    """Decode every clean target once. `cache` saves the result and is reused if files match."""
    root = Path(data.root)
    folders = {"train": (data.train_input, data.train_target),
               "test": (data.test_input, data.test_target)}
    items = [(split, pair) for split, (inputs, targets) in folders.items()
             for pair in list_pairs(root / inputs, root / targets)]
    splits = np.array([split for split, _ in items])
    stems = np.array([pair.stem for _, pair in items])
    paths = [pair.target for _, pair in items]
    bytes_on_disk = np.array([path.stat().st_size for path in paths])

    if cache and cache.exists():
        with np.load(cache) as saved:
            if (np.array_equal(saved["splits"], splits) and np.array_equal(saved["stems"], stems)
                    and np.array_equal(saved["bytes_on_disk"], bytes_on_disk)):
                print(f"reusing {cache}", flush=True)
                return Scan(splits, stems, paths, saved["digests"], saved["thumbnails"])

    digests, thumbnails = [], []
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:  # PIL releases the GIL while decoding
        for n, (digest, thumbnail) in enumerate(pool.map(_signature, paths), 1):
            digests.append(digest)
            thumbnails.append(thumbnail)
            if n % 500 == 0 or n == len(paths):
                print(f"scanned {n}/{len(paths)} targets", flush=True)
    result = Scan(splits, stems, paths, np.array(digests), np.stack(thumbnails))
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, splits=splits, stems=stems, bytes_on_disk=bytes_on_disk,
                            digests=result.digests, thumbnails=result.thumbnails)
    return result


def _unit(thumbnails: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-length rows, so a dot product is a correlation. Flat images give zeros."""
    flat = thumbnails.reshape(len(thumbnails), -1).astype(np.float32)
    flat -= flat.mean(1, keepdims=True)
    length = np.linalg.norm(flat, axis=1, keepdims=True)
    return np.where(length > 1e-2, flat / np.maximum(length, 1e-2), 0.0).astype(np.float32)


def find_matches(scanned: Scan, floor: float) -> list[Match]:
    """Every pair scoring at least `floor`, identical images scoring 1."""
    unit = _unit(scanned.thumbnails)
    mirrored = _unit(scanned.thumbnails[:, :, ::-1])
    found = {}
    for start in range(0, len(unit), _BLOCK):
        block = unit[start:start + _BLOCK]
        similarity = np.maximum(block @ unit.T, block @ mirrored.T)
        rows, cols = np.nonzero(similarity >= floor)
        later = cols > rows + start
        for row, col in zip(rows[later], cols[later]):
            found[int(row) + start, int(col)] = min(float(similarity[row, col]), 1.0)

    identical = {}
    for index, digest in enumerate(scanned.digests):
        identical.setdefault(str(digest), []).append(index)
    for members in identical.values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                found[a, b] = 1.0
    return [Match(a, b, similarity) for (a, b), similarity in sorted(found.items())]


def group(count: int, matches: list[Match], threshold: float) -> list[list[int]]:
    """Connected components: if A matches B and B matches C, all three share a background."""
    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for match in matches:
        if match.similarity >= threshold:
            parent[find(match.b)] = find(match.a)
    groups = {}
    for i in range(count):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def plan_splits(scanned: Scan, matches: list[Match], data: DataConfig, seed: int) -> dict:
    """The leakage-checked manifest. Training images that share a background with test are dropped."""
    kept, dropped, test_images = [], [], 0
    for members in group(len(scanned.stems), matches, data.leakage_threshold):
        train = [str(scanned.stems[i]) for i in members if scanned.splits[i] == "train"]
        tests = len(members) - len(train)
        test_images += tests
        if tests:
            dropped += train
        elif train:
            kept.append(train)
    manifest = make_splits([stem for members in kept for stem in members], data.split_sizes, seed,
                           groups=kept, dropped=len(dropped))
    manifest["leakage"] = {
        "method": METHOD,
        "threshold": data.leakage_threshold,
        "test_images": test_images,
        "sizes": {name: len(stems) for name, stems in manifest["splits"].items()},
        "dropped_train": sorted(dropped),
        "shared_backgrounds": sorted(sorted(members) for members in kept if len(members) > 1),
    }
    return manifest
