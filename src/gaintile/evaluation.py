"""Score the pipeline on a split. Every method must be measured through this code."""

import argparse
import csv
import json
from pathlib import Path

import torch

from . import checkpoint, distributed
from .config import RefineConfig, load_config
from .data.pairs import Pair, load_pair, load_split
from .metrics import METRICS
from .models.base import Base
from .models.refiner import build_refiner
from .pipeline import restore
from .selectors import random_selector


def fp16(device: torch.device, enabled: bool = True):
    """FP16 mixed precision as in training. CUDA only; elsewhere everything stays float32."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=enabled and device.type == "cuda")


def every_tile(refiner, settings: RefineConfig) -> dict:
    """`evaluate`'s `refine` for refining all tiles; which selector ranks them makes no difference."""
    return {"refiner": refiner, "selector": random_selector(0), "budget": 1.0,
            "taper": settings.taper, "chunk_size": settings.chunk_size}


@torch.no_grad()
def evaluate(model, pairs: list[Pair], device, metrics=tuple(METRICS), rank: int = 0, world: int = 1,
             refine: dict | None = None):
    """Return (means over all images, per-image rows for this rank).

    Each value is computed per image and then averaged, for the untouched input and the output.
    `refine` holds the refinement arguments of `pipeline.restore`; with it the base output is
    also scored, so what refinement adds can be read off.
    """
    scored = ("input", "base", "output") if refine else ("input", "output")
    columns = [f"{who}_{name}" for who in scored for name in metrics]
    sums = torch.zeros(len(columns) + 1, dtype=torch.float64, device=device)
    rows = []
    for pair in pairs[rank::world]:
        x, t = (image[None].to(device) for image in load_pair(pair))
        result = restore(model, x, **(refine or {}))
        images = {"input": x, "base": result.y0, "output": result.output}
        row = {"image": pair.stem}
        for who in scored:
            for name in metrics:
                row[f"{who}_{name}"] = METRICS[name](images[who][0], t[0])
        rows.append(row)
        sums[:-1] += torch.tensor([row[c] for c in columns], dtype=torch.float64, device=device)
        sums[-1] += 1
    sums = distributed.total(sums)
    means = dict(zip(columns, (sums[:-1] / sums[-1]).tolist()))
    means["images"] = int(sums[-1])
    return means, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on one split")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="the base")
    parser.add_argument("--refiner", help="refiner checkpoint; refines every tile")
    parser.add_argument("--split", default="val", choices=["train", "scorer", "val", "test"])
    parser.add_argument("--final", action="store_true", help="required to open the test split")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("the test split is for final results only; pass --final to use it")

    cfg = load_config(args.config, args.overrides)
    _, _, device = distributed.setup()
    model = Base().to(device).eval()
    model.load_state_dict(checkpoint.load(args.checkpoint)["model"])
    refine = None
    if args.refiner:
        refiner = build_refiner(cfg.refiner).to(device).eval()
        refiner.load_state_dict(checkpoint.load(args.refiner)["model"])
        refine = every_tile(refiner, cfg.refine)
    pairs = load_split(cfg.data, args.split)
    means, rows = evaluate(model, pairs[: args.limit or None], device, refine=refine)

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_{args.split}.json").write_text(json.dumps(means, indent=2))
    with open(out / f"eval_{args.split}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
