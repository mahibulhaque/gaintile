"""Per-tile gains and the oracle quality-versus-tiles curve (spec stage 4).

    torchrun --standalone --nproc_per_node=2 -m gaintile.gains --config configs/probe.yaml \
        --checkpoint /path/base/best.pt --refiner /path/probe/best.pt

The gain of a tile is the drop in squared error from refining it, and can be negative. Cores do
not overlap and the refiner reads the frozen base output, so refining every tile once through
`pipeline.restore` gives all gains at once: sort them, accumulate, convert to PSNR for each
image, then average over images.

Writes into `out_dir`: `oracle_<split>.json` (summary and gate numbers),
`gates_<split>.txt` (each gate as pass or fail), `oracle_<split>_curve.csv`,
`oracle_<split>_images.csv` and `gains_<split>.npz` (the gains of every tile, row-major, keyed by
image name).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import checkpoint, distributed
from .config import RefineConfig, load_config
from .data.pairs import Pair, load_pair, load_split
from .evaluation import every_tile
from .geometry import TILE, tile_grid
from .metrics import psnr_rgb
from .models.base import Base
from .models.refiner import build_refiner
from .pipeline import restore
from .selectors import oracle_selector

BUDGETS = (0.1, 0.25, 0.5, 1.0)  # the spec's budgets
GATE_BUDGET = 0.5
GATE_1_DB = 1.0    # G, PSNR with every tile refined minus PSNR of the base
GATE_2_SHARE = 0.9  # share of G the oracle keeps at GATE_BUDGET


def tile_sse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared error of every tile of two (3, H, W) images, summed over channels, row-major.

    Only pixels inside the image count.
    """
    error = (prediction.double() - target.double()).pow(2).sum(dim=0)
    height, width = error.shape
    rows, cols = tile_grid(height, width)
    error = F.pad(error, (0, cols * TILE - width, 0, rows * TILE - height))
    return error.reshape(rows, TILE, cols, TILE).sum(dim=(1, 3)).flatten()


def oracle_curve(gains: torch.Tensor, base_sse: float, values: int) -> torch.Tensor:
    """PSNR of one image with the best K tiles refined, for K = 0 to the number of tiles.

    base_sse: squared error of the base output. values: how many numbers the image holds.
    """
    order = gains.argsort(descending=True, stable=True)  # the order `restore` selects in
    removed = F.pad(gains[order].cumsum(0), (1, 0))
    return -10 * torch.log10((base_sse - removed).clamp_min(0) / values)


@torch.no_grad()
def tile_gains(base, refiner, x: torch.Tensor, t: torch.Tensor, settings: RefineConfig):
    """Refine every tile once. Returns that restoration, the base's tile errors and the gains."""
    every = restore(base, x, **every_tile(refiner, settings))
    before = tile_sse(every.y0[0], t)
    return every, before, (before - tile_sse(every.output[0], t)).cpu()


@torch.no_grad()
def image_oracle(base, refiner, x: torch.Tensor, t: torch.Tensor,
                 settings: RefineConfig) -> dict:
    """Gains and curve of one image, x (1, 3, H, W) and t (3, H, W).

    `pipeline_full` and `pipeline_half` are PSNRs measured on images `restore` returns, to
    check the curve against: every tile refined, and the oracle selector at half the tiles.
    """
    every, before, gains = tile_gains(base, refiner, x, t, settings)
    half = restore(base, x, **{**every_tile(refiner, settings), "selector": oracle_selector(gains),
                               "budget": GATE_BUDGET})
    return {"gains": gains,
            "curve": oracle_curve(gains, float(before.sum()), t.numel()),
            "pipeline_full": psnr_rgb(every.output[0], t),
            "pipeline_half": psnr_rgb(half.output[0], t)}


def oracle_study(base, refiner, pairs: list[Pair], device, settings: RefineConfig,
                 rank: int = 0, world: int = 1) -> list[dict]:
    """`image_oracle` for every pair, shared between ranks and returned in the order of `pairs`."""
    records = []
    for index in range(rank, len(pairs), world):
        x, t = (image.to(device) for image in load_pair(pairs[index]))
        record = image_oracle(base, refiner, x[None], t, settings)
        records.append({"index": index, "image": pairs[index].stem, **record})
    return sorted(distributed.gather(records), key=lambda record: record["index"])


def _at(record: dict, budget: float) -> float:
    """The curve of one image at a budget, with the K that `restore` would use."""
    return float(record["curve"][round(budget * len(record["gains"]))])


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def summarise(records: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    """Return (summary with gate numbers, mean curve, one row per image)."""
    most = max(len(r["gains"]) for r in records)
    curve = [{"budget": k / most, "tiles": k, "psnr_rgb": _mean(_at(r, k / most) for r in records)}
             for k in range(most + 1)]
    images = [{"image": r["image"], "base_psnr_rgb": _at(r, 0.0),
               **{f"oracle_{budget:.0%}": _at(r, budget) for budget in BUDGETS}}
              for r in records]

    base = _mean(_at(r, 0.0) for r in records)
    oracle = {f"{budget:.0%}": _mean(_at(r, budget) for r in records) for budget in BUDGETS}
    gain = oracle["100%"] - base
    share = (oracle[f"{GATE_BUDGET:.0%}"] - base) / gain if gain > 0 else None
    gains = torch.cat([r["gains"] for r in records])
    summary = {
        "images": len(records),
        "base_psnr_rgb": base,
        "all_tiles_psnr_rgb": oracle["100%"],
        "oracle_psnr_rgb": oracle,
        "G_db": gain,
        "share_of_G_at_50%": share,
        "gate_1": {"needs": f"G >= {GATE_1_DB} dB", "pass": gain >= GATE_1_DB},
        "gate_2": {"needs": f"share >= {GATE_2_SHARE}",
                   "pass": share is not None and share >= GATE_2_SHARE},
        "negative_gain_fraction": float((gains < 0).double().mean()),
        # Largest difference over images between the curve and the pipeline's own output.
        "curve_error_db": {
            "all_tiles": max(abs(_at(r, 1.0) - r["pipeline_full"]) for r in records),
            "oracle_50%": max(abs(_at(r, GATE_BUDGET) - r["pipeline_half"]) for r in records)},
    }
    return summary, curve, images


def gate_report(summary: dict) -> str:
    """Gates 1 and 2 as pass or fail with their numbers, and what the spec says to do next."""
    def verdict(gate: str) -> str:
        return "PASS" if summary[gate]["pass"] else "FAIL"

    share = summary["share_of_G_at_50%"]
    kept = "undefined (G <= 0)" if share is None else f"{share:.4f}"
    if not summary["gates_apply"]:
        following = ("Pipeline check only: the gates are decided with the paper refiner on the "
                     "whole validation split.")
    elif not summary["gate_1"]["pass"]:
        following = "Next: fix or enlarge the refiner before judging routing."
    elif not summary["gate_2"]["pass"]:
        following = "Next: stop the routing method and report the oracle study."
    else:
        following = "Next: cache the gains and train the scorer (spec stage 6)."
    return "\n".join([
        f"{summary['split']} split, {summary['images']} images, {summary['refiner']} refiner, "
        f"taper {summary['taper']}",
        f"base {summary['base_psnr_rgb']:.4f} dB, all tiles {summary['all_tiles_psnr_rgb']:.4f} dB, "
        f"oracle at 50% {summary['oracle_psnr_rgb']['50%']:.4f} dB",
        f"Gate 1 ({summary['gate_1']['needs']}): {verdict('gate_1')}, G = {summary['G_db']:.4f} dB",
        f"Gate 2 ({summary['gate_2']['needs']}): {verdict('gate_2')}, share of G kept at 50% = {kept}",
        following])


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_models(cfg, base_path: str, refiner_path: str, device):
    """The base and refiner of two checkpoints, refusing a refiner trained on another base."""
    base = Base()
    base.load_state_dict(checkpoint.load(base_path)["model"])
    state = checkpoint.load(refiner_path)
    trained_on = state.get("schedule", {}).get("base")
    if trained_on is not None and trained_on != checkpoint.checksum(base):
        raise ValueError(f"{refiner_path} was trained on another base than {base_path}")
    refiner = build_refiner(cfg.refiner)
    refiner.load_state_dict(state["model"])
    return base.to(device).eval(), refiner.to(device).eval()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Per-tile gains and the oracle curve")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="the base")
    parser.add_argument("--refiner", required=True, help="refiner checkpoint")
    parser.add_argument("--split", default="val", choices=["train", "scorer", "val", "test"])
    parser.add_argument("--final", action="store_true", help="required to open the test split")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("the test split is for final results only; pass --final to use it")

    cfg = load_config(args.config, args.overrides)
    rank, world, device = distributed.setup()
    try:
        base, refiner = load_models(cfg, args.checkpoint, args.refiner, device)

        pairs = load_split(cfg.data, args.split)
        records = oracle_study(base, refiner, pairs[: args.limit or None], device, cfg.refine,
                               rank, world)
        if rank:
            return
        summary, curve, images = summarise(records)
        # The spec sets the gates for the paper refiner on the whole validation split.
        summary = {"split": args.split, "refiner": cfg.refiner, "taper": cfg.refine.taper,
                   "gates_apply": (cfg.refiner == "paper" and args.split == "val"
                                   and len(records) == len(pairs)),
                   **summary}
        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"oracle_{args.split}.json").write_text(json.dumps(summary, indent=2))
        write_csv(out / f"oracle_{args.split}_curve.csv", curve)
        write_csv(out / f"oracle_{args.split}_images.csv", images)
        np.savez_compressed(out / f"gains_{args.split}.npz",
                            **{r["image"]: r["gains"].numpy() for r in records})
        report = gate_report(summary)
        (out / f"gates_{args.split}.txt").write_text(report + "\n")
        print(json.dumps(summary, indent=2))
        print(report)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
