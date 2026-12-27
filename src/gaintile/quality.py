"""The oracle study's quality table: input, base, all tiles refined and the oracle at 50%.
`--full-frame` adds one full-frame pass of the refiner, `--fp16` runs the models in FP16.

    torchrun --standalone --nproc_per_node=2 -m gaintile.quality --config configs/paper.yaml \
        --checkpoint /path/base/best.pt --refiner /path/paper/best.pt

Writes into `out_dir`: `quality_<split>.json` (each metric per method, averaged over images) and
`quality_<split>.csv` (one row per image and method, which `gaintile.failures` reads).
"""

import argparse
import json
from pathlib import Path

import torch

from . import distributed
from .config import RefineConfig, load_config
from .data.pairs import Pair, load_pair, load_split
from .evaluation import every_tile, fp16
from .gains import GATE_BUDGET, load_models, tile_gains, write_csv
from .metrics import METRICS, boundary_psnr, load_lpips
from .pipeline import restore, restore_full_frame
from .selectors import oracle_selector

METHODS = ("input", "base", "all", "oracle50")


@torch.no_grad()
def method_outputs(base, refiner, x: torch.Tensor, t: torch.Tensor,
                   settings: RefineConfig, full_frame: bool = False,
                   half_precision: bool = False) -> dict[str, torch.Tensor]:
    """The (3, H, W) image of every method, for x (1, 3, H, W) and t (3, H, W)."""
    with fp16(x.device, half_precision):
        every, _, gains = tile_gains(base, refiner, x, t, settings)
        half = restore(base, x, **{**every_tile(refiner, settings),
                                   "selector": oracle_selector(gains), "budget": GATE_BUDGET})
        outputs = dict(zip(METHODS, (x[0], every.y0[0], every.output[0], half.output[0])))
        if full_frame:
            outputs["full_frame"] = restore_full_frame(base, x, refiner).output[0]
    return outputs


def score(image: torch.Tensor, target: torch.Tensor, perceptual=None) -> dict[str, float]:
    """Every quality metric of one (3, H, W) image. `perceptual` is LPIPS, see `load_lpips`."""
    row = {name: metric(image, target) for name, metric in METRICS.items()}
    row["psnr_boundary"], row["psnr_interior"] = boundary_psnr(image, target)
    if perceptual is not None:
        row["lpips"] = perceptual(image, target)
    return row


def quality_study(base, refiner, pairs: list[Pair], device, settings: RefineConfig,
                  perceptual=None, rank: int = 0, world: int = 1, full_frame: bool = False,
                  half_precision: bool = False) -> list[dict]:
    """One row per image and method, shared between ranks and returned in the order of `pairs`."""
    rows = []
    for index in range(rank, len(pairs), world):
        x, t = (image.to(device) for image in load_pair(pairs[index]))
        outputs = method_outputs(base, refiner, x[None], t, settings, full_frame, half_precision)
        for method, image in outputs.items():
            rows.append({"index": index, "image": pairs[index].stem, "method": method,
                         **score(image, t, perceptual)})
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
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("the test split is for final results only; pass --final to use it")

    cfg = load_config(args.config, args.overrides)
    rank, world, device = distributed.setup()
    try:
        base, refiner = load_models(cfg, args.checkpoint, args.refiner, device)
        perceptual = None if args.no_lpips else load_lpips(
            cfg.metrics.lpips_net, device, cfg.metrics.lpips_tile)
        pairs = load_split(cfg.data, args.split)
        rows = quality_study(base, refiner, pairs[: args.limit or None], device, cfg.refine,
                             perceptual, rank, world, args.full_frame, args.fp16)
        if rank:
            return
        means = summarise(rows)
        summary = {"split": args.split, "images": len(rows) // len(means),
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
