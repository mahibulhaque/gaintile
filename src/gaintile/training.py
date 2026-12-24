"""Train the base: mixed precision, multi-GPU, resumable, with a session time limit."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from . import checkpoint, distributed
from .config import Config, load_config, to_dict
from .data.pairs import load_split
from .data.samples import StepBatches, TileSamples, collate
from .evaluation import evaluate
from .losses import charbonnier
from .models.base import Base


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _schedule_key(cfg: Config, world: int) -> dict:
    """Settings that must not change across a resume, or the data order or LR would differ."""
    return {"world": world, "images_per_gpu": cfg.data.images_per_gpu,
            "crops_per_image": cfg.data.crops_per_image, "crop": cfg.data.crop,
            "seed": cfg.train.seed, "steps": cfg.train.steps,
            "lr": cfg.train.lr, "min_lr": cfg.train.min_lr}


def train(cfg: Config, resume_from: str | None = None, stop_after: int | None = None) -> int:
    """Run until `train.steps`, the time limit, or `stop_after`. Return the step reached."""
    started = time.time()
    rank, world, device = distributed.setup()
    torch.manual_seed(cfg.train.seed)
    out = Path(cfg.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)

    model = Base().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.train.steps,
                                                           eta_min=cfg.train.min_lr)
    amp = cfg.train.amp and device.type == "cuda"  # T4: fp16 with gradient scaling
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    step, best = 0, float("-inf")
    last = out / "last.pt"
    source = resume_from or (last if last.exists() else None)
    if source:
        state = checkpoint.load(source)
        if state["schedule"] != _schedule_key(cfg, world):
            raise ValueError(f"Cannot resume: checkpoint has {state['schedule']}, "
                             f"this run has {_schedule_key(cfg, world)}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best"]

    wrapped = DistributedDataParallel(model) if world > 1 else model
    train_pairs, val_pairs = load_split(cfg.data, "train"), load_split(cfg.data, "val")
    samples = TileSamples(train_pairs, cfg.data.crop, cfg.data.crops_per_image, cfg.train.seed)
    batches = StepBatches(cfg.data.images_per_gpu, rank, world, step, cfg.train.steps)
    loader = DataLoader(samples, batch_sampler=batches, num_workers=cfg.data.workers,
                        collate_fn=collate, pin_memory=device.type == "cuda")

    def record(entry: dict):
        if rank == 0:
            print(json.dumps(entry), flush=True)
            with open(out / "metrics.jsonl", "a") as handle:
                handle.write(json.dumps(entry) + "\n")

    def save(path: Path):
        if rank == 0:
            checkpoint.save(path, {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "best": best, "schedule": _schedule_key(cfg, world)})

    if rank == 0:
        (out / "run.json").write_text(json.dumps(
            {"config": to_dict(cfg), "commit": _commit(), "world": world}, indent=2))
        if not json.loads(Path(cfg.data.splits).read_text())["leakage_checked"]:
            print("WARNING: splits have not been checked for shared backgrounds")
        print(f"training from step {step} of {cfg.train.steps} on {world} x {device.type}")

    first_step, loop_started, saved = step, time.time(), time.time()
    for batch in loader:
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            y0 = wrapped(batch["coarse"], batch["x"], batch["top"], batch["left"])
        loss = charbonnier(y0.float(), batch["t"], cfg.train.charbonnier_eps)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step += 1

        if step % cfg.train.log_every == 0:
            per_step = (time.time() - loop_started) / (step - first_step)
            record({"step": step, "loss": loss.item(), "lr": scheduler.get_last_lr()[0],
                    "seconds_per_step": round(per_step, 4),
                    "hours_left": round(per_step * (cfg.train.steps - step) / 3600, 2)})

        if step % cfg.train.val_every == 0 or step == cfg.train.steps:
            model.eval()
            means, _ = evaluate(model, val_pairs[: cfg.train.val_images or None], device,
                                metrics=("psnr_rgb",), rank=rank, world=world)
            model.train()
            record({"step": step, "val": means})
            if means["output_psnr_rgb"] > best:
                best = means["output_psnr_rgb"]
                save(out / "best.pt")
            save(last)

        if time.time() - saved > cfg.train.checkpoint_minutes * 60:
            save(last)
            saved = time.time()

        out_of_time = cfg.train.max_hours and time.time() - started > cfg.train.max_hours * 3600
        if distributed.any_true(bool(out_of_time) or step == stop_after, device):
            break

    save(last)
    return step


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
