"""Tiny fake deraining data for tests and smoke runs. Not for any reported result."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def write_dataset(root: str, train: int = 20, test: int = 4, height: int = 256, width: int = 384,
                  seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for split, count in (("train", train), ("test", test)):
        for kind in ("input", "target"):
            Path(root, split, kind).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            small = rng.integers(20, 200, (height // 32, width // 32, 3), dtype=np.uint8)
            clean = np.asarray(Image.fromarray(small).resize((width, height), Image.BICUBIC)) / 255
            rainy = 0.8 * clean + 0.15  # a global veil the base can undo
            for _ in range(60):  # short bright streaks it cannot
                y, x = rng.integers(0, height - 16), rng.integers(0, width - 1)
                rainy[y:y + 16, x:x + 1] += 0.3
            for kind, image in (("input", rainy), ("target", clean)):
                pixels = (image.clip(0, 1) * 255).round().astype(np.uint8)
                Image.fromarray(pixels).save(Path(root, split, kind, f"{i:05d}.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    write_dataset(parser.parse_args().root)
