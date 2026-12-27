"""List the worst images of a method, and draw them.

    python -m gaintile.failures --results runs/paper/quality_val.csv --method oracle50

`--against all` ranks by how far a method falls behind another, instead of by its own score.
`--view DIR` (with `--config`, `--checkpoint`, `--refiner`) saves one PNG per listed image:
whole images on top (input, method, target), and below them the same three at full resolution
around the method's worst tile.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import distributed
from .config import load_config
from .data.pairs import load_pair, load_split
from .gains import BUDGETS, GATE_BUDGET, load_models, tile_sse
from .geometry import TILE, tile_grid
from .quality import method_name, method_outputs

LOWER_IS_BETTER = ("lpips",)
ORACLE = {method_name("oracle", budget): budget for budget in BUDGETS}
RANDOM = tuple(method_name("random", budget) for budget in BUDGETS)
METHODS = ("input", "base", "all", *ORACLE, *RANDOM, "full_frame")


def worst_cases(rows: list[dict], method: str, metric: str = "psnr_rgb", count: int = 10,
                against: str | None = None) -> list[tuple[str, float]]:
    """(image, value) of the worst images first.

    The value is the method's metric, or with `against` the method's minus the other method's.
    Rows may hold strings, as read from the CSV.
    """
    def values(name: str) -> dict[str, float]:
        found = {row["image"]: float(row[metric]) for row in rows if row["method"] == name}
        if not found:
            raise ValueError(f"No rows for method {name!r}")
        return found

    own = values(method)
    if against:
        other = values(against)
        own = {image: value - other[image] for image, value in own.items()}
    kept = [(image, value) for image, value in own.items() if value == value]  # drop NaN
    return sorted(kept, key=lambda item: item[1], reverse=metric in LOWER_IS_BETTER)[:count]


def panel(x: torch.Tensor, output: torch.Tensor, target: torch.Tensor,
          width: int = 640, crop: int = 3 * TILE) -> torch.Tensor:
    """(3, H, W): the three whole images, and under them crops around the worst tile."""
    images = (x, output, target)
    height, full_width = target.shape[-2:]
    width, crop = min(width, full_width), min(crop, height, full_width)
    worst = int(tile_sse(output, target).argmax())
    row, col = divmod(worst, tile_grid(height, full_width)[1])
    top = min(max(row * TILE + TILE // 2 - crop // 2, 0), height - crop)
    left = min(max(col * TILE + TILE // 2 - crop // 2, 0), full_width - crop)

    def strip(parts):
        return torch.cat(parts, dim=2)

    whole = strip([F.interpolate(i[None], size=(round(height * width / full_width), width),
                                 mode="area")[0] for i in images])
    close = strip([i[:, top:top + crop, left:left + crop] for i in images])
    widest = max(whole.shape[2], close.shape[2])
    return torch.cat([F.pad(part, (0, widest - part.shape[2])) for part in (whole, close)], dim=1)


def _save(image: torch.Tensor, path: Path) -> None:
    pixels = (image.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(np.ascontiguousarray(pixels)).save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Worst images of a method")
    parser.add_argument("--results", required=True, help="quality_<split>.csv")
    parser.add_argument("--method", default="oracle50", choices=METHODS)
    parser.add_argument("--metric", default="psnr_rgb")
    parser.add_argument("--against", choices=METHODS)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--view", help="folder for one picture per listed image")
    parser.add_argument("--config")
    parser.add_argument("--checkpoint", help="the base")
    parser.add_argument("--refiner")
    parser.add_argument("--split", default="val", choices=["train", "scorer", "val", "test"])
    parser.add_argument("--final", action="store_true", help="required to open the test split")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    if args.view and not (args.config and args.checkpoint and args.refiner):
        parser.error("--view needs --config, --checkpoint and --refiner")
    if args.view and args.method in (*RANDOM, "full_frame"):
        parser.error(f"--view cannot draw {args.method}; use it with --against instead")
    if args.view and args.split == "test" and not args.final:
        parser.error("the test split is for final results only; pass --final to use it")

    with open(args.results, newline="") as handle:
        rows = list(csv.DictReader(handle))
    worst = worst_cases(rows, args.method, args.metric, args.count, args.against)
    label = f"{args.method} - {args.against}" if args.against else args.method
    print(f"worst {len(worst)} by {args.metric}, {label}")
    for image, value in worst:
        print(f"{image}  {value:.4f}")
    if not args.view:
        return

    cfg = load_config(args.config, args.overrides)
    _, _, device = distributed.setup()
    base, refiner = load_models(cfg, args.checkpoint, args.refiner, device)
    pairs = {pair.stem: pair for pair in load_split(cfg.data, args.split)}
    out = Path(args.view)
    out.mkdir(parents=True, exist_ok=True)
    for place, (stem, _) in enumerate(worst, 1):
        x, t = (image.to(device) for image in load_pair(pairs[stem]))
        output = method_outputs(base, refiner, x[None], t, cfg.refine,
                                (ORACLE.get(args.method, GATE_BUDGET),))[args.method]
        _save(panel(x, output, t), out / f"{place:02d}_{stem}.png")


if __name__ == "__main__":
    main()
