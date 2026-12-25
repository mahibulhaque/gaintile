"""Run before a long training run: check that resume works here and project the GPU hours.

    torchrun --standalone --nproc_per_node=2 -m gaintile.preflight --config configs/base.yaml
    torchrun --standalone --nproc_per_node=2 -m gaintile.preflight --config configs/probe.yaml \
        --run refiner --set base_checkpoint=/path/best.pt

It trains the base (or, with `--run refiner`, the refiner) for `--steps` steps twice, once
straight through and once stopped halfway and resumed, and compares the weights. The straight
run times a training step, and the peak GPU memory of training is recorded. One validation
pass and a few full evaluations are timed too. The real run's schedule is used, and nothing is
written outside `out_dir/preflight` and `out_dir/preflight.json`.
"""

import argparse
import json
import math
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch

from . import checkpoint, distributed
from .config import Config, load_config
from .data.pairs import load_split
from .loop import TrainingRun, fit
from .train_refiner import refiner_run
from .training import base_run

SESSION_HOURS = 11.0  # used when train.max_hours is 0
RUNS = {"base": base_run, "refiner": refiner_run}


def project(step_seconds: float, val_seconds: float, eval_seconds_per_image: float, steps: int,
            val_every: int, eval_images: int, gpus: int, session_hours: float) -> dict:
    """Hours for the whole run. A session holds all GPUs, so GPU hours are wall hours x GPUs."""
    validations = math.ceil(steps / val_every)  # the last step always validates
    training = (steps * step_seconds + validations * val_seconds) / 3600
    evaluation = eval_images * eval_seconds_per_image / 3600  # one process, one GPU busy
    return {"training_hours": round(training, 3),
            "full_evaluation_hours": round(evaluation, 3),
            "session_hours_total": round(training + evaluation, 3),
            "gpu_hours_total": round((training + evaluation) * gpus, 3),
            "training_sessions": math.ceil(training / session_hours)}


def _step_seconds(log: Path) -> float:
    """Seconds per step between the first and last log entries, so warm-up is not counted."""
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    timed = [e for e in entries if "seconds_per_step" in e]
    first, last = timed[0], timed[-1]
    return ((last["seconds_per_step"] * last["step"] - first["seconds_per_step"] * first["step"])
            / (last["step"] - first["step"]))


def preflight(cfg: Config, steps: int = 200, eval_images: int = 20,
              tolerance: float = 1e-4,
              build: Callable[[Config, torch.device], TrainingRun] = base_run) -> dict | None:
    """Return the report on rank 0 and None on the other ranks."""
    rank, world, device = distributed.setup()
    steps = min(steps, cfg.train.steps)
    if steps < 2:
        raise ValueError(f"preflight needs at least 2 steps, got {steps}")
    folder = Path(cfg.out_dir) / "preflight"
    if rank == 0 and folder.exists():
        shutil.rmtree(folder)  # a left-over checkpoint would be resumed
    distributed.barrier()

    # None of the changed settings is part of the schedule.
    short = replace(cfg.train, log_every=max(1, steps // 4), val_every=cfg.train.steps + 1,
                    max_hours=0.0)
    whole = replace(cfg, out_dir=str(folder / "whole"), train=short)
    parts = replace(cfg, out_dir=str(folder / "parts"), train=short)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        for part, stop in ((whole, steps), (parts, steps // 2), (parts, steps)):
            fit(part, lambda device: build(part, device), stop_after=stop)
    finally:
        torch.backends.cudnn.deterministic = deterministic
    # Read before validation and evaluation, which work on whole images.
    peak_gb = (round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
               if device.type == "cuda" else None)

    run = build(cfg, device)
    run.model.eval()
    started = time.perf_counter()
    with torch.no_grad():
        run.validate(rank, world)
    val_seconds = time.perf_counter() - started

    pairs = load_split(cfg.data, "val")
    sample = pairs[: max(eval_images, world)]
    started = time.perf_counter()
    run.evaluate(sample, rank, world)
    # Each rank scored its share, so this is one process's time per image.
    per_image = (time.perf_counter() - started) / math.ceil(len(sample) / world)

    if rank != 0:
        return None
    a, b = (checkpoint.load(folder / name / "last.pt")["model"] for name in ("whole", "parts"))
    difference = max(float((a[key] - b[key]).abs().max()) for key in a)
    step_seconds = _step_seconds(folder / "whole" / "metrics.jsonl")
    gpus = world if device.type == "cuda" else 0
    report = {
        "gpus": gpus, "steps_checked": steps, "peak_training_memory_gb": peak_gb,
        "resume_max_weight_difference": difference, "resume_ok": difference <= tolerance,
        "seconds_per_step": round(step_seconds, 4),
        "seconds_per_validation": round(val_seconds, 1),
        "evaluation_seconds_per_image": round(per_image, 2),
        **project(step_seconds, val_seconds, per_image, cfg.train.steps, cfg.train.val_every,
                  len(pairs), gpus, cfg.train.max_hours or SESSION_HOURS)}
    (Path(cfg.out_dir) / "preflight.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check resume and project GPU hours")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--run", choices=list(RUNS), default="base", help="what will be trained")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    try:
        report = preflight(cfg, args.steps, build=RUNS[args.run])
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if report:
        print(json.dumps(report, indent=2))
        if not report["resume_ok"]:
            sys.exit("resume check failed: the resumed weights differ; do not start the long run")


if __name__ == "__main__":
    main()
