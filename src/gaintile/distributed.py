"""The few things that differ between one process and `torchrun` with several."""

import os

import torch
import torch.distributed as dist


def setup() -> tuple[int, int, torch.device]:
    """Return (rank, world size, device) and join the process group when launched by torchrun."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if cuda else "gloo")
    return rank, world, device


def is_main() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def barrier() -> None:
    """Wait for every rank, so that none reads a file rank 0 is still writing."""
    if dist.is_initialized():
        dist.barrier()


def total(values: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(values)
    return values


def gather(items: list) -> list:
    """The items of every rank, in rank order, on every rank."""
    if not dist.is_initialized():
        return items
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, items)
    return [item for part in parts for item in part]


def any_true(flag: bool, device: torch.device) -> bool:
    """Make every rank agree to stop when one of them wants to."""
    return bool(total(torch.tensor([float(flag)], device=device)).item() > 0)
