"""Image metrics. All take (3, H, W) RGB tensors in [0, 1].

`psnr_rgb` is the spec's definition (float, no border crop) and matches the gain/SSE algebra.
`psnr_y` and `ssim_y` follow the official 4K-Rain13K script (UDR-Mixer metrics/PSNR_SSIM.py,
default settings): 8-bit images, BT.601 Y channel, 4-pixel border crop. Use these to compare
with published numbers.

`boundary_psnr` splits `psnr_rgb` into the strips along internal tile edges and the rest, so
seams cannot hide in the average. LPIPS needs the optional `lpips` package (see `load_lpips`).
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from .geometry import TILE

_BORDER = 4
STRIP = 8  # pixels each side of an internal tile edge; fixed, whatever taper a run uses


def psnr_rgb(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = (prediction.clamp(0, 1).double() - target.double()).pow(2).mean()
    return float(-10 * torch.log10(mse))


def _y255(image: torch.Tensor) -> torch.Tensor:
    r, g, b = (image.clamp(0, 1).double() * 255).round() / 255
    y = 65.481 * r + 128.553 * g + 24.966 * b + 16
    return y[_BORDER:-_BORDER, _BORDER:-_BORDER]


def psnr_y(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = (_y255(prediction) - _y255(target)).pow(2).mean()
    return float(10 * torch.log10(255.0 ** 2 / mse))


def ssim_y(prediction: torch.Tensor, target: torch.Tensor) -> float:
    a, b = _y255(prediction)[None, None], _y255(target)[None, None]
    x = torch.arange(11, dtype=torch.float64, device=a.device) - 5
    g = torch.exp(-x ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()

    def blur(t):  # separable Gaussian, valid region only
        return F.conv2d(F.conv2d(t, g.view(1, 1, 11, 1)), g.view(1, 1, 1, 11))

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    score = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(score.mean())


def boundary_mask(height: int, width: int, device=None) -> torch.Tensor:
    """(height, width), True within `STRIP` pixels of an internal tile edge, on either side."""

    def near(size: int) -> torch.Tensor:
        position = torch.arange(size, device=device)
        edge = (position + TILE // 2) // TILE * TILE  # nearest multiple of TILE
        return (edge > 0) & (edge < size) & (position >= edge - STRIP) & (position < edge + STRIP)

    return near(height)[:, None] | near(width)[None, :]


def boundary_psnr(prediction: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """(boundary, interior) RGB PSNR. NaN for a region that has no pixels."""
    error = (prediction.clamp(0, 1).double() - target.double()).pow(2).mean(dim=0)
    mask = boundary_mask(*error.shape, device=error.device)
    return tuple(float(-10 * torch.log10(error[region].mean())) for region in (mask, ~mask))


def tiled_distance(distance: Callable, prediction: torch.Tensor, target: torch.Tensor,
                   tile: int = 0) -> float:
    """A perceptual distance over a whole image, or averaged over tiles of at most `tile` pixels.

    distance: takes two (1, 3, H, W) images and returns one value. With `tile` > 0 each side is
    cut into the fewest nearly equal parts of at most `tile` pixels, and the values are weighted
    by tile area. The cut depends only on the image size, so every method gets the same one.
    """
    a, b = prediction.clamp(0, 1)[None], target[None]
    if not tile:
        return float(distance(a, b))
    height, width = a.shape[-2:]
    rows, cols = -(-height // tile), -(-width // tile)
    total = 0.0
    for row_a, row_b in zip(a.tensor_split(rows, dim=-2), b.tensor_split(rows, dim=-2)):
        for part_a, part_b in zip(row_a.tensor_split(cols, dim=-1), row_b.tensor_split(cols, dim=-1)):
            total += float(distance(part_a, part_b)) * part_a.shape[-2] * part_a.shape[-1]
    return total / (height * width)


def load_lpips(net: str, device, tile: int = 0) -> Callable:
    """LPIPS as a metric function. The first call downloads the backbone weights."""
    try:
        import lpips
    except ImportError as error:
        raise ImportError('LPIPS needs the lpips package: pip install -e ".[metrics]"') from error
    model = lpips.LPIPS(net=net).to(device).eval()

    @torch.no_grad()
    def distance(a, b):
        return model(a.float(), b.float(), normalize=True)  # normalize: inputs are in [0, 1]

    return lambda prediction, target: tiled_distance(distance, prediction, target, tile)


METRICS = {"psnr_rgb": psnr_rgb, "psnr_y": psnr_y, "ssim_y": ssim_y}
