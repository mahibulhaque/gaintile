"""Does the crop cache load at training speed? Run under torchrun on the training machine.

    torchrun --standalone --nproc_per_node=2 -m gaintile.bench_cache --config configs/base.yaml

Three timings, with every GPU's process loading at once:

- the loader alone, per batch;
- base training on cached batches, and how long each step waits for data;
- one step of the paper refiner, the heaviest model the loader will have to feed.

The loader keeps up if a batch takes no longer to load than a paper refiner step takes. The
paper step here omits y0 and the FFT loss, so it is shorter than real training and the test is
strict. Measure with the cache where training will read it: a cache just written is still in
memory and loads faster.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from . import distributed
from .config import Config, load_config
from .data.cache import CachedSamples, CropCache
from .data.pairs import load_stems
from .data.samples import collate
from .loop import StepBatches
from .losses import charbonnier
from .models.base import Base
from .models.refiner import PaperRefiner

WARMUP = 5
TILES_PER_GPU = 32  # the spec's paper refiner batch


def _mean_over_ranks(value: float, world: int, device) -> float:
    return float(distributed.total(torch.tensor(value, dtype=torch.float64, device=device))) / world


def _batches(cfg, samples, rank, world, first_step, steps, device):
    batches = StepBatches(cfg.data.images_per_gpu, rank, world, first_step,
                          first_step + WARMUP + steps)
    return iter(DataLoader(samples, batch_sampler=batches, num_workers=cfg.data.workers,
                           collate_fn=collate, pin_memory=device.type == "cuda"))


def _loader_seconds(batches, steps, device) -> float:
    for _ in range(WARMUP):
        next(batches)
    started = time.perf_counter()
    for _ in range(steps):
        {key: value.to(device, non_blocking=True) for key, value in next(batches).items()}
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - started) / steps


def _base_step_seconds(cfg, batches, steps, world, device) -> tuple[float, float]:
    """(seconds per step, of which waiting for data) for base training in fp16."""
    model = Base().to(device)
    wrapped = DistributedDataParallel(model) if world > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
    scaler = torch.amp.GradScaler("cuda")
    waited = 0.0
    for step in range(WARMUP + steps):
        if step == WARMUP:
            started, waited = time.perf_counter(), 0.0
        before = time.perf_counter()
        batch = next(batches)
        waited += time.perf_counter() - before
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            y0 = wrapped(batch["coarse"], batch["x"], batch["top"], batch["left"])
        scaler.scale(charbonnier(y0.float(), batch["t"], mask=batch["mask"])).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
    return (time.perf_counter() - started) / steps, waited / steps


def _paper_step_seconds(steps, device) -> float:
    model = PaperRefiner().to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda")
    crops = torch.rand(TILES_PER_GPU, 6, model.crop, model.crop, device=device)
    for step in range(WARMUP + steps):
        if step == WARMUP:
            torch.cuda.synchronize()
            started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            residual = model(crops)
        scaler.scale(residual.float().abs().mean()).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / steps


def bench(cfg: Config, steps: int = 100) -> dict:
    rank, world, device = distributed.setup()
    samples = CachedSamples(CropCache(cfg.data.cache), load_stems(cfg.data, "train"),
                            cfg.data.crops_per_image, cfg.train.seed)

    def mean(value):
        return _mean_over_ranks(value, world, device)

    tiles = cfg.data.images_per_gpu * cfg.data.crops_per_image
    loader = mean(_loader_seconds(_batches(cfg, samples, rank, world, 0, steps, device),
                                  steps, device))
    report = {"gpus": world if device.type == "cuda" else 0, "workers_per_gpu": cfg.data.workers,
              "tiles_per_gpu_batch": tiles,
              "loader_seconds_per_batch": round(loader, 4),
              "loader_tiles_per_second_all_gpus": round(tiles * world / loader),
              "loading_hours_base_20k_steps": round(loader * 20_000 / 3600, 2),
              "loading_hours_paper_200k_steps": round(
                  loader * TILES_PER_GPU / tiles * 200_000 / 3600, 2)}
    if device.type == "cuda":
        later = _batches(cfg, samples, rank, world, WARMUP + steps, steps, device)  # unread images
        step, wait = _base_step_seconds(cfg, later, steps, world, device)
        paper = mean(_paper_step_seconds(min(steps, 30), device))
        report.update({
            "base_step_seconds": round(mean(step), 4),
            "base_data_wait_seconds": round(mean(wait), 4),
            "paper_refiner_step_seconds": round(paper, 4),
            "loader_keeps_up_with_paper_refiner": loader * TILES_PER_GPU / tiles <= paper})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Time loading from the crop cache")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    try:
        report = bench(cfg, args.steps)
        if distributed.is_main():
            out = Path(cfg.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "bench_cache.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
