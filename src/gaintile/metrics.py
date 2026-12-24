"""Image metrics. All take (3, H, W) RGB tensors in [0, 1].

`psnr_rgb` is the spec's definition (float, no border crop) and matches the gain/SSE algebra.
`psnr_y` and `ssim_y` follow the official 4K-Rain13K script (UDR-Mixer metrics/PSNR_SSIM.py,
default settings): 8-bit images, BT.601 Y channel, 4-pixel border crop. Use these to compare
with published numbers.
"""

import torch
import torch.nn.functional as F

_BORDER = 4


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


METRICS = {"psnr_rgb": psnr_rgb, "psnr_y": psnr_y, "ssim_y": ssim_y}
