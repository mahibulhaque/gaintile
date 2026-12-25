"""The training loop shared by every stage: mixed precision, multi-GPU, resume, time limit,
validation, checkpoints and logging. What is being trained comes in as a `TrainingRun`."""

import json
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

from . import checkpoint, distributed
from .config import Config, to_dict


class StepBatches:
    """Batch sampler yielding this rank's sample positions for each remaining step."""

    def __init__(self, batch: int, rank: int, world: int, start: int, steps: int):
        self.batch, self.rank, self.world, self.start, self.steps = batch, rank, world, start, steps

    def __iter__(self):
        for step in range(self.start, self.steps):
            first = (step * self.world + self.rank) * self.batch
            yield list(range(first, first + self.batch))

    def __len__(self):
        return self.steps - self.start


@dataclass
class TrainingRun:
    model: nn.Module  # the only thing optimised and checkpointed
    samples: Dataset  # indexed by sample position, see StepBatches
    batch_size: int   # samples per rank per step
    predict: Callable  # (model, batch) -> prediction; runs under autocast
    loss: Callable     # (prediction, batch) -> scalar; cast to float32 here if it matters
    validate: Callable  # (rank, world) -> (metrics to log, score where higher is better)
    schedule: dict = field(default_factory=dict)  # extra settings a resume must not change
    collate: Callable | None = None
    evaluate: Callable | None = None  # (pairs, rank, world) -> full evaluation, all metrics


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _carry_over(source: Path, out: Path, step: int, best: float) -> None:
    """Bring `best.pt` and the log along when resuming from another folder.

    On Kaggle the earlier session's output is attached read-only, and only what is written to
    this session's folder is kept. `best.pt` is rewritten only when validation improves.
    """
    folder = source.parent
    if folder.resolve() == out.resolve():
        return
    if best > float("-inf"):
        if not (folder / "best.pt").exists():
            raise FileNotFoundError(f"{folder / 'best.pt'} not found: resume from a folder that "
                                    f"holds both {source.name} and best.pt")
        shutil.copyfile(folder / "best.pt", out / "best.pt")  # copyfile: stays writable
    log, kept = folder / "metrics.jsonl", out / "metrics.jsonl"
    if log.exists() and not kept.exists():
        # Steps logged after the checkpoint was written will run again.
        kept.write_text("".join(line for line in log.read_text().splitlines(keepends=True)
                                if json.loads(line)["step"] <= step))


def fit(cfg: Config, build: Callable[[torch.device], TrainingRun],
        resume_from: str | None = None, stop_after: int | None = None) -> int:
    """Run until `train.steps`, the time limit, or `stop_after`. Return the step reached.

    `build` is called after seeding, so fresh weights depend only on `train.seed`.
    """
    started = time.time()
    rank, world, device = distributed.setup()
    torch.manual_seed(cfg.train.seed)
    out = Path(cfg.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)

    run = build(device)
    model = run.model
    # Changing any of these would change the data order or the learning rate.
    schedule = {"world": world, "batch_size": run.batch_size, "seed": cfg.train.seed,
                "steps": cfg.train.steps, "lr": cfg.train.lr, "min_lr": cfg.train.min_lr,
                **run.schedule}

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
        if state["schedule"] != schedule:
            raise ValueError(f"Cannot resume: checkpoint has {state['schedule']}, "
                             f"this run has {schedule}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best"]
        if rank == 0:
            _carry_over(Path(source), out, step, best)

    wrapped = DistributedDataParallel(model) if world > 1 else model
    batches = StepBatches(run.batch_size, rank, world, step, cfg.train.steps)
    loader = DataLoader(run.samples, batch_sampler=batches, num_workers=cfg.data.workers,
                        collate_fn=run.collate, pin_memory=device.type == "cuda")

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
                "step": step, "best": best, "schedule": schedule})

    if rank == 0:
        (out / "run.json").write_text(json.dumps(
            {"config": to_dict(cfg), "commit": _commit(), "world": world}, indent=2))
        print(f"training from step {step} of {cfg.train.steps} on {world} x {device.type}")

    first_step, loop_started, saved = step, time.time(), time.time()
    for batch in loader:
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            prediction = run.predict(wrapped, batch)
        loss = run.loss(prediction, batch)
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
            with torch.no_grad():
                metrics, score = run.validate(rank, world)
            model.train()
            record({"step": step, "val": metrics})
            if score > best:
                best = score
                save(out / "best.pt")
            save(last)

        if time.time() - saved > cfg.train.checkpoint_minutes * 60:
            save(last)
            saved = time.time()

        out_of_time = cfg.train.max_hours and time.time() - started > cfg.train.max_hours * 3600
        if distributed.any_true(bool(out_of_time) or step == stop_after, device):
            break

    save(last)
    distributed.barrier()
    return step
