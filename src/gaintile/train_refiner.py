"""Train a refiner on the frozen base: what the loop needs for it and its command line.

    torchrun --standalone --nproc_per_node=2 -m gaintile.train_refiner \
        --config configs/probe.yaml --set base_checkpoint=/path/best.pt

Each step computes y0 with the frozen base on the unmirrored crops, then mirrors the sample,
refines it, and blends the core residual into y0 with the pipeline's taper. Only the refiner
is optimised and checkpointed. Validation refines every tile through `pipeline.restore`.
"""

import argparse
import json
import zlib
from pathlib import Path

import torch

from . import checkpoint, distributed
from .config import Config, load_config
from .data.cache import CachedSamples, CropCache
from .data.pairs import load_split, load_stems
from .data.samples import collate
from .evaluation import evaluate, every_tile
from .geometry import TILE, taper_weights
from .loop import TrainingRun, fit
from .losses import charbonnier, fft_l1
from .models.base import Base
from .models.refiner import build_refiner


def _frozen_base(path: str, device: torch.device) -> tuple[Base, int]:
    """The trained base, and a checksum of its weights so that a resume cannot swap it."""
    if not path:
        raise ValueError("base_checkpoint is empty: set it to the trained base's best.pt")
    base = Base()
    base.load_state_dict(checkpoint.load(path)["model"])
    checksum = zlib.crc32(b"".join(v.numpy().tobytes() for v in base.state_dict().values()))
    return base.to(device).eval().requires_grad_(False), checksum


def _mirror(values: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    """Mirror left to right those of (N, C, H, W) `values` where `flip` (N,) is True."""
    return torch.where(flip[:, None, None, None], values.flip(-1), values)


def refiner_run(cfg: Config, device: torch.device) -> TrainingRun:
    base, base_checksum = _frozen_base(cfg.base_checkpoint, device)
    model = build_refiner(cfg.refiner).to(device)
    halo, core = model.halo, slice(model.halo, model.halo + TILE)
    if not cfg.data.cache or cfg.data.crop != TILE:
        raise ValueError(f"refiner training reads {TILE} px grid tiles from the crop cache: "
                         f"set data.cache, and data.crop to {TILE}")
    cache = CropCache(cfg.data.cache)
    samples = CachedSamples(cache, load_stems(cfg.data, "train"), cfg.data.crops_per_image,
                            cfg.train.seed, halo=halo, flip=False)
    val_pairs = load_split(cfg.data, "val")
    if distributed.is_main() and not json.loads(Path(cfg.data.splits).read_text())["leakage_checked"]:
        print("WARNING: splits have not been checked for shared backgrounds")

    def predict(net, batch):
        """Return (y1, t, mask) for every core, (B * K, C, TILE, TILE), y1 unclipped."""
        x = batch["x"]
        with torch.no_grad(), torch.autocast(device.type, enabled=False):  # float32, as in restore
            y0 = base(batch["coarse"], x, batch["top"], batch["left"])
        weights = torch.cat([
            taper_weights(height, width, tiles, cfg.refine.taper)
            for (height, width), tiles in zip(batch["size"].tolist(), batch["tiles"])])
        flip = batch["flip"].repeat_interleave(x.shape[1])
        crops = _mirror(torch.cat([x, y0], dim=2).flatten(0, 1), flip)
        y0, weights, t, mask = (
            _mirror(values, flip) for values in
            (y0.flatten(0, 1)[..., core, core], weights, batch["t"].flatten(0, 1),
             batch["mask"].flatten(0, 1)))
        residual = net(crops)[..., core, core].float()
        return y0 + residual * weights, t, mask

    def loss(prediction, batch):
        y1, t, mask = prediction
        return (charbonnier(y1, t, cfg.train.charbonnier_eps, mask)
                + cfg.train.fft_weight * fft_l1(y1, t, mask))

    def validate(rank, world):
        means, _ = evaluate(base, val_pairs[: cfg.train.val_images or None], device,
                            metrics=("psnr_rgb",), rank=rank, world=world,
                            refine=every_tile(model, cfg.refine))
        return means, means["output_psnr_rgb"]

    return TrainingRun(
        model=model, samples=samples, batch_size=cfg.data.images_per_gpu, collate=collate,
        predict=predict, loss=loss, validate=validate,
        schedule={"crops_per_image": cfg.data.crops_per_image, "crop": cfg.data.crop,
                  "cache": cache.identity, "base": base_checksum, "refiner": cfg.refiner,
                  "taper": cfg.refine.taper, "fft_weight": cfg.train.fft_weight,
                  "charbonnier_eps": cfg.train.charbonnier_eps},
        evaluate=lambda pairs, rank, world: evaluate(
            base, pairs, device, rank=rank, world=world, refine=every_tile(model, cfg.refine)))


def train(cfg: Config, resume_from: str | None = None, stop_after: int | None = None) -> int:
    return fit(cfg, lambda device: refiner_run(cfg, device), resume_from, stop_after)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a refiner on the frozen base")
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
