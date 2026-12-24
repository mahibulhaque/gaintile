"""Score the pipeline on a split. Every method must be measured through this code."""

import argparse
import csv
import json
from pathlib import Path

import torch

from . import checkpoint, distributed
from .config import load_config
from .data.pairs import Pair, load_pair, load_split
from .metrics import METRICS
from .models.base import Base
from .pipeline import restore


@torch.no_grad()
def evaluate(model, pairs: list[Pair], device, metrics=tuple(METRICS), rank: int = 0, world: int = 1):
    """Return (means over all images, per-image rows for this rank).

    Each value is computed per image and then averaged, for the untouched input and the output.
    """
    columns = [f"{who}_{name}" for who in ("input", "output") for name in metrics]
    sums = torch.zeros(len(columns) + 1, dtype=torch.float64, device=device)
    rows = []
    for pair in pairs[rank::world]:
        x, t = (image[None].to(device) for image in load_pair(pair))
        images = {"input": x, "output": restore(model, x).output}
        row = {"image": pair.stem}
        for who, image in images.items():
            for name in metrics:
                row[f"{who}_{name}"] = METRICS[name](image[0], t[0])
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
    parser.add_argument("--checkpoint", required=True)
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
    pairs = load_split(cfg.data, args.split)
    means, rows = evaluate(model, pairs[: args.limit or None], device)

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
