"""Latency and peak memory of the dense references, at batch size 1.

    CUDA_VISIBLE_DEVICES=0 python -m gaintile.latency --config configs/paper.yaml \
        --checkpoint /path/base/best.pt --refiner /path/paper/best.pt

Methods: `base` alone, `all` (the refiner on every tile) and `full_frame` (one pass of the
refiner over the whole image). `--budgets` adds `tiles<percent>`: the base and the refiner on that
share of tiles, scattered over the image. It stands for any selector at that budget, and leaves
out the cost of choosing the tiles. On a GPU the models run in FP16 and the clock is read only
after the GPU has finished. The time covers `pipeline.restore` from an input already on the
device to an output still on it: decoding and host transfers are left out. The input is random
noise, because the work of these methods does not depend on what the image shows.

Writes `latency.json` into `out_dir`. A method that runs out of memory is recorded there with
`fits: false`.
"""

import argparse
import json
import math
import statistics
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch

from .config import RefineConfig, load_config
from .evaluation import fp16
from .gains import load_models
from .geometry import tile_grid
from .pipeline import restore, restore_full_frame

MIB = 2 ** 20


def timed_methods(base, refiner, x: torch.Tensor, settings: RefineConfig,
                  budgets: tuple[float, ...] = ()) -> dict[str, Callable]:
    """One call per method, restoring `x` (1, 3, H, W)."""
    rows, cols = tile_grid(*x.shape[-2:])

    def in_order(x, y0):
        # Every tile is refined, so ranking them would only add time to the dense reference.
        return torch.zeros(rows * cols, device=x.device)

    scattered = torch.randperm(rows * cols, generator=torch.Generator().manual_seed(0))
    scattered = scattered.float().to(x.device)

    def at_random(x, y0):
        return scattered

    chunks = {"taper": settings.taper, "chunk_size": settings.chunk_size}
    return {"base": partial(restore, base, x),
            **{f"tiles{round(budget * 100)}":
               partial(restore, base, x, refiner, at_random, budget, **chunks)
               for budget in budgets if budget < 1},  # a budget of 1 is `all`
            "all": partial(restore, base, x, refiner, in_order, 1.0, **chunks),
            "full_frame": partial(restore_full_frame, base, x, refiner)}


def measure(run: Callable, device: torch.device, runs: int, warmup: int) -> dict:
    """Time `runs` calls after `warmup` untimed ones. Memory is None without a GPU.

    Peak memory includes what is resident before the call: the weights and the input.
    `allocated` is what tensors use, `reserved` what PyTorch's allocator holds.
    """
    cuda = device.type == "cuda"

    def synchronise():
        if cuda:
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        run()  # the result is dropped at once, so it never adds to the next call's peak
    synchronise()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(runs):
        synchronise()
        start = time.perf_counter()
        run()
        synchronise()
        times.append(1000 * (time.perf_counter() - start))
    times.sort()
    return {"median_ms": statistics.median(times), "min_ms": times[0],
            "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB if cuda else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB if cuda else None}


def benchmark(methods: dict[str, Callable], device: torch.device, runs: int,
              warmup: int) -> dict[str, dict]:
    """`measure` every method. One that does not fit in memory does not stop the others."""
    results = {}
    for name, run in methods.items():
        if device.type == "cuda":
            torch.cuda.empty_cache()  # so reserved memory is this method's own
        try:
            results[name] = {"fits": True, **measure(run, device, runs, warmup)}
        except torch.cuda.OutOfMemoryError as error:
            results[name] = {"fits": False, "error": str(error).splitlines()[0]}
    return results


def table(results: dict[str, dict]) -> str:
    """The results as a Markdown table."""
    def cell(value):
        return "n/a" if value is None else f"{value:.1f}"

    names = ("median_ms", "min_ms", "p95_ms", "peak_allocated_mib", "peak_reserved_mib")
    lines = ["| method | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for method, result in results.items():
        values = [cell(result[n]) for n in names] if result["fits"] else ["does not fit"] * len(names)
        lines.append(f"| {method} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Latency and peak memory of the dense references")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="the base")
    parser.add_argument("--refiner", required=True, help="refiner checkpoint")
    parser.add_argument("--runs", type=int, default=100, help="timed calls per method")
    parser.add_argument("--warmup", type=int, default=20, help="untimed calls before them")
    parser.add_argument("--height", type=int, default=2160)
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--budgets", type=float, nargs="+", default=[],
                        help="also time refining these shares of tiles")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be at least 1 and --warmup at least 0")
    if not all(0 < budget <= 1 for budget in args.budgets):
        parser.error("--budgets must be above 0 and at most 1")

    cfg = load_config(args.config, args.overrides)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    base, refiner = load_models(cfg, args.checkpoint, args.refiner, device)
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(1, 3, args.height, args.width, generator=generator).to(device)
    with fp16(device):
        results = benchmark(timed_methods(base, refiner, x, cfg.refine, tuple(args.budgets)), device,
                            args.runs, args.warmup)

    rows, cols = tile_grid(args.height, args.width)
    summary = {"device": torch.cuda.get_device_name(device) if cuda else "cpu",
               "torch": torch.__version__, "precision": "fp16" if cuda else "fp32",
               "batch": 1, "height": args.height, "width": args.width,
               "runs": args.runs, "warmup": args.warmup, "refiner": cfg.refiner,
               "tiles": rows * cols, "taper": cfg.refine.taper,
               "chunk_size": cfg.refine.chunk_size,  # of `all` and `tiles*`
               "methods": results}
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency.json").write_text(json.dumps(summary, indent=2))
    print(f"{summary['device']}, {summary['precision']}, {args.height} x {args.width}, "
          f"median of {args.runs} runs, chunk size {cfg.refine.chunk_size}")
    print(table(results))


if __name__ == "__main__":
    main()
