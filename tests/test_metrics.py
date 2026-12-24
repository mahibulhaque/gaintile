import math

import torch

from gaintile.metrics import psnr_rgb, psnr_y, ssim_y


def test_known_values():
    target = torch.full((3, 32, 32), 0.5)
    assert math.isclose(psnr_rgb(target + 0.1, target), 20.0, abs_tol=1e-4)
    image = torch.rand(3, 32, 32)
    assert psnr_y(image, image) == float("inf")
    assert math.isclose(ssim_y(image, image), 1.0, abs_tol=1e-9)


def test_y_channel_ignores_the_border():
    target = torch.rand(3, 32, 32)
    changed = target.clone()
    changed[:, :4] = 0
    assert psnr_y(changed, target) == float("inf")
