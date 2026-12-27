"""The oracle study's quality table: input, base, all tiles refined and the oracle at 50%.
`--budgets` sets other shares of tiles for the oracle, `--random-seeds` adds random selection at
the same shares, as the mean over that many seeds of each image's metrics. `--full-frame` adds one
full-frame pass of the refiner, `--fp16` runs the models in FP16.

    torchrun --standalone --nproc_per_node=2 -m gaintile.quality --config configs/paper.yaml \
        --checkpoint /path/base/best.pt --refiner /path/paper/best.pt

Writes into `out_dir`: `quality_<split>.json` (each metric per method, averaged over images) and
`quality_<split>.csv` (one row per image and method, which `gaintile.failures` reads).
"""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import torch

from . import distributed
from .config import RefineConfig, load_config
from .data.pairs import Pair, load_pair, load_split
from .evaluation import fp16
from .gains import GATE_BUDGET, load_models, tile_gains, write_csv
from .geometry import TILE, write_back
from .metrics import METRICS, boundary_psnr, load_lpips
from .pipeline import Restoration, restore_full_frame, top_tiles
from .selectors import random_selector


def method_name(kind: str, budget: float) -> str:
    """`oracle` or `random` at a budget, for example `oracle50`."""
    return f"{kind}{round(budget * 100)}"


def only_tiles(every: Restoration, tiles: torch.Tensor) -> torch.Tensor:
    """What `restore` returns when it refines `tiles` alone, cut from the all-tiles result.

    Cores do not overlap and each is tapered on its own, so no second refiner pass is needed.
    """
    height, width = every.y0.shape[-2:]
    ones = every.y0.new_ones(len(tiles), 1, TILE, TILE)
    refined = write_back(ones, tiles.to(every.y0.device), height, width) > 0
    return torch.where(refined, every.output[0], every.y0[0])


@torch.no_grad()
def method_images(base, refiner, x: torch.Tensor, t: torch.Tensor, settings: RefineConfig,
                  full_frame: bool = False, half_precision: bool = False,
                  budgets: tuple[float, ...] = (GATE_BUDGET,),
                  random_seeds: int = 0) -> Iterator[tuple[str, torch.Tensor]]:
    """(method, (3, H, W) image), one at a time, for x (1, 3, H, W) and t (3, H, W).

    A random method comes once per seed. A budget of 1 gives no image of its own, because it
    is the same image as `all`.
    """
    with fp16(x.device, half_precision):
        every, _, gains = tile_gains(base, refiner, x, t, settings)
    yield "input", x[0]
    yield "base", every.y0[0]
    yield "all", every.output[0]
    for budget in budgets:
        if budget == 1:
            continue
        yield method_name("oracle", budget), only_tiles(every, top_tiles(gains, budget))
        for seed in range(random_seeds):
            scores = random_selector(seed)(x, every.y0)
            yield method_name("random", budget), only_tiles(every, top_tiles(scores, budget))
    if full_frame:
        with fp16(x.device, half_precision):
            output = restore_full_frame(base, x, refiner).output[0]
        yield "full_frame", output


def method_outputs(base, refiner, x: torch.Tensor, t: torch.Tensor, settings: RefineConfig,
                   budgets: tuple[float, ...] = (GATE_BUDGET,)) -> dict[str, torch.Tensor]:
    """The (3, H, W) image of every method that has one image: all but random selection."""
    images = dict(method_images(base, refiner, x, t, settings, budgets=budgets))
    if 1 in budgets:
        images[method_name("oracle", 1)] = images["all"]
    return images


def score(image: torch.Tensor, target: torch.Tensor, perceptual=None) -> dict[str, float]:
    """Every quality metric of one (3, H, W) image. `perceptual` is LPIPS, see `load_lpips`."""
    row = {name: metric(image, target) for name, metric in METRICS.items()}
    row["psnr_boundary"], row["psnr_interior"] = boundary_psnr(image, target)
    if perceptual is not None:
        row["lpips"] = perceptual(image, target)
    return row


def quality_study(base, refiner, pairs: list[Pair], device, settings: RefineConfig,
                  perceptual=None, rank: int = 0, world: int = 1, full_frame: bool = False,
                  half_precision: bool = False, budgets: tuple[float, ...] = (GATE_BUDGET,),
                  random_seeds: int = 0) -> list[dict]:
    """One row per image and method, shared between ranks and returned in the order of `pairs`."""
    rows = []
    for index in range(rank, len(pairs), world):
        x, t = (image.to(device) for image in load_pair(pairs[index]))
        scores = {}
        for method, image in method_images(base, refiner, x[None], t, settings, full_frame,
                                           half_precision, budgets, random_seeds):
            scores.setdefault(method, []).append(score(image, t, perceptual))
        if 1 in budgets:  # every tile is refined, however they were ranked
            scores[method_name("oracle", 1)] = scores["all"]
            if random_seeds:
                scores[method_name("random", 1)] = scores["all"]
        for method, own in scores.items():
            rows.append({"index": index, "image": pairs[index].stem, "method": method,
                         **{name: sum(seed[name] for seed in own) / len(own) for name in own[0]}})
    rows = sorted(distributed.gather(rows), key=lambda row: row["index"])  # stable
    return [{key: value for key, value in row.items() if key != "index"} for row in rows]


def summarise(rows: list[dict]) -> dict[str, dict[str, float]]:
    """{method: {metric: mean over images}}. Each value is computed per image first."""
    means = {}
    for method in dict.fromkeys(row["method"] for row in rows):
        own = [row for row in rows if row["method"] == method]
        means[method] = {name: sum(row[name] for row in own) / len(own)
                         for name in own[0] if name not in ("image", "method")}
    return means


def table(means: dict[str, dict[str, float]]) -> str:
    """The summary as a Markdown table."""
    names = list(next(iter(means.values())))
    lines = ["| method | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| {method} | " + " | ".join(f"{values[n]:.4f}" for n in names) + " |"
              for method, values in means.items()]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quality metrics of the oracle study")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="the base")
    parser.add_argument("--refiner", required=True, help="refiner checkpoint")
    parser.add_argument("--split", default="val", choices=["train", "scorer", "val", "test"])
    parser.add_argument("--final", action="store_true", help="required to open the test split")
    parser.add_argument("--no-lpips", action="store_true", help="leave LPIPS out")
    parser.add_argument("--full-frame", action="store_true",
                        help="add one full-frame pass of the refiner")
    parser.add_argument("--fp16", action="store_true", help="run the models in FP16 (CUDA only)")
    parser.add_argument("--budgets", type=float, nargs="+", default=[GATE_BUDGET],
                        help="shares of tiles the oracle and random selection refine")
    parser.add_argument("--random-seeds", type=int, default=0,
                        help="add random selection, averaged over this many seeds")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("the test split is for final results only; pass --final to use it")
    if not all(0 < budget <= 1 for budget in args.budgets):
        parser.error("--budgets must be above 0 and at most 1")
    if args.random_seeds < 0:
        parser.error("--random-seeds must be at least 0")

    cfg = load_config(args.config, args.overrides)
    rank, world, device = distributed.setup()
    try:
        base, refiner = load_models(cfg, args.checkpoint, args.refiner, device)
        perceptual = None if args.no_lpips else load_lpips(
            cfg.metrics.lpips_net, device, cfg.metrics.lpips_tile)
        pairs = load_split(cfg.data, args.split)
        rows = quality_study(base, refiner, pairs[: args.limit or None], device, cfg.refine,
                             perceptual, rank, world, args.full_frame, args.fp16,
                             tuple(args.budgets), args.random_seeds)
        if rank:
            return
        means = summarise(rows)
        summary = {"split": args.split, "images": len(rows) // len(means),
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                   "budgets": args.budgets, "random_seeds": args.random_seeds,
                   "precision": "fp16" if args.fp16 and device.type == "cuda" else "fp32",
                   "refiner": cfg.refiner, "taper": cfg.refine.taper,
                   "lpips": None if args.no_lpips else
                   {"net": cfg.metrics.lpips_net, "tile": cfg.metrics.lpips_tile},
                   "methods": means}
        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"quality_{args.split}.json").write_text(json.dumps(summary, indent=2))
        write_csv(out / f"quality_{args.split}.csv", rows)
        print(table(means))
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
