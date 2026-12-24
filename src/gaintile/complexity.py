"""Multiply-adds, counted while a model runs: `python -m gaintile.complexity`.

Only convolutions are counted, as in the spec's table. Normalisation, activations and the
elementwise products in the paper refiner are left out.
"""

import torch
from torch import nn

from .config import REFINERS
from .geometry import TILE
from .models.refiner import build_refiner


def conv_multiply_adds(model: nn.Module, input_shape: tuple[int, ...]) -> int:
    """Multiply-adds of every `Conv2d` call in one forward pass on zeros of `input_shape`."""
    total = 0

    def count(conv, inputs, output):
        nonlocal total
        height, width = conv.kernel_size
        total += output.numel() * (conv.in_channels // conv.groups) * height * width

    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, nn.Conv2d)]
    try:
        with torch.no_grad():
            model(torch.zeros(input_shape))
    finally:
        for hook in hooks:
            hook.remove()
    return total


def main():
    print(f"{'refiner':8}{'crop':>6}{'per tile':>18}{'510 tiles':>18}{'255 tiles':>18}")
    for name in REFINERS:
        refiner = build_refiner(name)
        side = TILE + 2 * refiner.halo
        tile = conv_multiply_adds(refiner, (1, 6, side, side))
        print(f"{name:8}{side:>6}{tile:>18,}{510 * tile:>18,}{255 * tile:>18,}")


if __name__ == "__main__":
    main()
