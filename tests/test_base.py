import torch
import torch.nn.functional as F

from gaintile.geometry import sample_coarse
from gaintile.models.base import Base
from gaintile.pipeline import pool_coarse, restore


def trained_like():
    """A base whose head is not the identity."""
    torch.manual_seed(0)
    model = Base()
    torch.nn.init.normal_(model.head.weight, std=0.5)
    return model


def test_parameter_counts_match_spec():
    model = Base()
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(model.stem) == 672
    assert count(model.blocks) == 2520
    assert count(model.head) == 294
    assert count(model) == 3486


def test_fresh_weights_give_identity():
    x = torch.rand(1, 3, 64, 96)
    result = restore(Base(), x)
    torch.testing.assert_close(result.output, x)
    assert result.selected.numel() == 0


def test_full_image_sampling_is_bilinear_upsampling():
    maps = torch.rand(1, 6, 9, 16)
    zero = torch.zeros(1, dtype=torch.long)
    expected = F.interpolate(maps, scale_factor=8, mode="bilinear", align_corners=False)
    torch.testing.assert_close(sample_coarse(maps, zero, zero, 72, 128), expected)


def test_crop_output_equals_same_region_of_full_image():
    model = trained_like()
    x = torch.rand(1, 3, 160, 256)
    full = restore(model, x).y0
    top, left = torch.tensor([[0, 17, 32]]), torch.tensor([[0, 101, 128]])
    crops = torch.stack([x[0, :, a:a + 128, b:b + 128] for a, b in zip(top[0], left[0])])[None]
    out = model(pool_coarse(x), crops, top, left).clamp(0, 1)
    for i, (a, b) in enumerate(zip(top[0], left[0])):
        torch.testing.assert_close(out[0, i], full[0, :, a:a + 128, b:b + 128])
