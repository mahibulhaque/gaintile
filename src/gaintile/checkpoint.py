import os
import zlib
from pathlib import Path

import torch


def save(path: Path, state: dict) -> None:
    """Atomic: a session killed mid-write leaves the previous checkpoint intact."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def checksum(model: torch.nn.Module) -> int:
    """Identifies a model's weights. A refiner run records it for its frozen base."""
    return zlib.crc32(b"".join(v.cpu().numpy().tobytes() for v in model.state_dict().values()))


def load(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)
