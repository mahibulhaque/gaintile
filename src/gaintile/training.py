"""Train the base: what the loop needs for it and its command line. The loop is in `loop`."""

import argparse
import json
from pathlib import Path

import torch

from . import distributed
from .config import Config, load_config
from .data.cache import CachedSamples, CropCache
from .data.pairs import load_split, load_stems
from .data.samples import TileSamples, collate
from .evaluation import evaluate
from .geometry import TILE
from .loop import TrainingRun, fit
from .losses import charbonnier
from .models.base import Base


def base_run(cfg: Config, device: torch.device) -> TrainingRun:
    model = Base().to(device)
    val_pairs = load_split(cfg.data, "val")
    schedule = {"crops_per_image": cfg.data.crops_per_image, "crop": cfg.data.crop}
    if cfg.data.cache:
        if cfg.data.crop != TILE:
            raise ValueError(f"the crop cache holds {TILE} px tiles; data.crop is {cfg.data.crop}")
        cache = CropCache(cfg.data.cache)
        samples = CachedSamples(cache, load_stems(cfg.data, "train"), cfg.data.crops_per_image,
                                cfg.train.seed)
        schedule["cache"] = cache.identity  # other crops would change the data a resume sees
    else:
        samples = TileSamples(load_split(cfg.data, "train"), cfg.data.crop,
                              cfg.data.crops_per_image, cfg.train.seed)
    if distributed.is_main() and not json.loads(Path(cfg.data.splits).read_text())["leakage_checked"]:
        print("WARNING: splits have not been checked for shared backgrounds")

    def validate(rank, world):
        means, _ = evaluate(model, val_pairs[: cfg.train.val_images or None], device,
                            metrics=("psnr_rgb",), rank=rank, world=world)
        return means, means["output_psnr_rgb"]

    return TrainingRun(
        model=model, samples=samples, batch_size=cfg.data.images_per_gpu, collate=collate,
        predict=lambda net, batch: net(batch["coarse"], batch["x"], batch["top"], batch["left"]),
        loss=lambda y0, batch: charbonnier(y0.float(), batch["t"], cfg.train.charbonnier_eps,
                                           batch.get("mask")),
        validate=validate,
        schedule=schedule,
        evaluate=lambda pairs, rank, world: evaluate(model, pairs, device, rank=rank, world=world))


def train(cfg: Config, resume_from: str | None = None, stop_after: int | None = None) -> int:
    return fit(cfg, lambda device: base_run(cfg, device), resume_from, stop_after)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the base")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-from", help="checkpoint to continue; default is out_dir/last.pt")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    try:
        train(load_config(args.config, args.overrides), args.resume_from)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
