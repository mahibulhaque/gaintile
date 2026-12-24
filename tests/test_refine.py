"""Selective refinement, tested through `pipeline.restore` (the spec's main seam)."""

import pytest
import torch
import torch.nn.functional as F

from gaintile.complexity import conv_multiply_adds
from gaintile.config import REFINERS, load_config
from gaintile.geometry import gather, valid_mask
from gaintile.models.base import Base
from gaintile.models.refiner import ProbeRefiner, build_refiner
from gaintile.pipeline import restore
from gaintile.selectors import random_selector


def parameters(module):
    return sum(p.numel() for p in module.parameters())


def test_probe_has_3651_parameters():
    assert parameters(ProbeRefiner()) == 3651


def test_paper_refiner_matches_the_spec(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: test\n")
    refiner = build_refiner(load_config(str(path), ["refiner=paper"]).refiner)
    assert parameters(refiner) == 299004
    assert parameters(refiner.stem) == 10416
    assert [parameters(block) for block in refiner.blocks] == [17712] * 16
    assert parameters(refiner.head) == 5196
    assert refiner.halo == 16
    assert refiner(torch.rand(2, 6, 160, 160)).shape == (2, 3, 160, 160)


@pytest.mark.parametrize("size, side, per_tile, all_tiles, half", [
    ("probe", 144, 73e6, 37e9, 19e9),
    ("paper", 160, 1.6e9, 818e9, 409e9)])
def test_multiply_adds_agree_with_the_spec(size, side, per_tile, all_tiles, half):
    measured = conv_multiply_adds(build_refiner(size), (1, 6, side, side))
    # The spec rounds its hand calculation to about two figures.
    assert measured == pytest.approx(per_tile, rel=0.01)
    assert measured * 510 == pytest.approx(all_tiles, rel=0.02)
    assert measured * 255 == pytest.approx(half, rel=0.02)


def test_config_selects_the_refiner(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: test\n")
    assert isinstance(build_refiner(load_config(str(path)).refiner), ProbeRefiner)
    with pytest.raises(ValueError, match="refiner"):
        load_config(str(path), ["refiner=large"])


@pytest.mark.parametrize("size", REFINERS)
def test_fresh_refiner_leaves_the_image_unchanged(size):
    x = torch.rand(1, 3, 256, 384)
    result = restore(Base(), x, build_refiner(size), random_selector(0), budget=1.0)
    torch.testing.assert_close(result.output, x)
    assert sorted(result.selected.tolist()) == list(range(6))
    assert result.scores.shape == (6,)


class Stub(torch.nn.Module):
    """A refiner with a known residual that records what it was given."""

    halo = 8

    def __init__(self, residual=lambda crops: torch.zeros_like(crops[:, :3])):
        super().__init__()
        self.residual, self.seen = residual, []

    def forward(self, crops):
        self.seen.append(crops.clone())
        return self.residual(crops)


def constant(value):
    return Stub(lambda crops: torch.full_like(crops[:, :3], value))


def pick(*tiles):
    """A selector that ranks the given tiles first."""
    def select(x, y0):
        scores = torch.zeros(-(-x.shape[-2] // 128) * -(-x.shape[-1] // 128))
        for rank, tile in enumerate(tiles):
            scores[tile] = len(tiles) - rank
        return scores
    return select


def perturbed():
    """A base and refiner that both change the image, strongly enough to clip."""
    torch.manual_seed(0)
    base, refiner = Base(), ProbeRefiner()
    torch.nn.init.normal_(base.head.weight, std=0.5)
    torch.nn.init.normal_(refiner.head.weight, std=0.05)
    return base, refiner


@pytest.fixture(scope="module")
def image_4k():
    return torch.rand(1, 3, 2160, 3840, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("budget, k", [(0.1, 51), (0.25, 128), (0.5, 255), (1.0, 510)])
def test_budget_sends_exactly_k_crops_to_the_refiner(image_4k, budget, k):
    refiner = Stub()
    result = restore(Base(), image_4k, refiner, random_selector(0), budget)
    assert sum(len(crops) for crops in refiner.seen) == k
    assert result.selected.unique().numel() == k
    assert result.scores.shape == (510,)


def test_zero_budget_returns_the_clipped_base_output():
    base, _ = perturbed()
    x = torch.rand(1, 3, 256, 384)
    refiner = constant(1.0)
    result = restore(base, x, refiner, random_selector(0), budget=0.0)
    torch.testing.assert_close(result.output, restore(base, x).output)
    assert result.output.min() >= 0 and result.output.max() <= 1
    assert result.selected.numel() == 0 and not refiner.seen


def test_full_budget_equals_refining_every_tile():
    base, refiner = perturbed()
    x = torch.rand(1, 3, 2160, 3840)
    every = restore(base, x, refiner, pick(), budget=1.0)
    assert sorted(every.selected.tolist()) == list(range(510))
    # Tiles refined alone, including a corner, an interior and a last-row one, match.
    expected = every.y0.clone()
    for tile in (0, 124, 480, 509):
        alone = restore(base, x, refiner, pick(tile), budget=1 / 510)
        row, col = divmod(tile, 30)
        core = (..., slice(row * 128, row * 128 + 128), slice(col * 128, col * 128 + 128))
        expected[core] = alone.output[core]
        torch.testing.assert_close(every.output[core], expected[core])


def test_tile_124_is_row_4_column_4(image_4k):
    refiner = constant(0.1)
    result = restore(Base(), image_4k * 0.5, refiner, pick(124), budget=1 / 510)
    assert result.selected.tolist() == [124]
    crop = refiner.seen[0][0, :3]
    torch.testing.assert_close(crop, image_4k[0, :, 504:648, 504:648] * 0.5)
    changed = (result.output != result.y0).any(dim=1)[0].nonzero()
    assert changed.min(dim=0).values.tolist() == [512, 512]
    assert changed.max(dim=0).values.tolist() == [639, 639]


def test_last_row_ignores_padded_pixels():
    def only_padding(crops):  # core rows 112 and below lie past a 2160-high image
        out = torch.zeros_like(crops[:, :3])
        out[:, :, 8 + 112:] = 0.5
        return out

    x = torch.rand(1, 3, 2160, 3840) * 0.5
    result = restore(Base(), x, Stub(only_padding), pick(480), budget=1 / 510)
    torch.testing.assert_close(result.output, result.y0)
    mask = valid_mask(2160, 3840, torch.tensor([0, 480]))
    assert mask.sum(dim=(1, 2, 3)).tolist() == [128 * 128, 112 * 128]


def test_padding_is_reflection():
    image = torch.rand(3, 240, 256)  # tiles 2 and 3 end 16 rows past the image
    padded = F.pad(image[None], (8, 8, 8, 8 + 16), mode="reflect")[0]
    crops = gather(image, torch.tensor([0, 3]), halo=8)
    torch.testing.assert_close(crops[0], padded[:, :144, :144])
    torch.testing.assert_close(crops[1], padded[:, 128:272, 128:272])


@pytest.mark.parametrize("taper, at_0, at_3", [(8, 0.009607, 0.402455), (4, 0.038060, 0.961940),
                                              (0, 1.0, 1.0)])
def test_taper_applies_to_internal_edges_only(taper, at_0, at_3):
    x = torch.full((1, 3, 256, 384), 0.5)
    result = restore(Base(), x, constant(0.1), pick(0), budget=1 / 6, taper=taper)
    weight = (result.output - result.y0)[0, 0] / 0.1
    assert weight[0, 0] == pytest.approx(1)  # image corner
    assert weight[64, 127].item() == pytest.approx(at_0, abs=1e-4)  # right tile edge
    assert weight[64, 124].item() == pytest.approx(at_3, abs=1e-4)
    assert weight[127, 127].item() == pytest.approx(at_0 ** 2, abs=1e-4)  # rows x columns
    assert weight[:, 128:].abs().max() == 0 and weight[128:].abs().max() == 0


@pytest.mark.parametrize("height, width", [(384, 512), (200, 320), (64, 96)])
def test_sse_drop_equals_the_sum_of_the_selected_gains(height, width):
    base, refiner = perturbed()
    x, t = torch.rand(2, 1, 3, height, width)
    tiles = -(-height // 128) * -(-width // 128)

    def sse(image):
        return (image.double() - t.double()).pow(2).sum().item()

    def run(order, k):
        return restore(base, x, refiner, pick(*order), budget=k / tiles)

    before = sse(restore(base, x).output)
    gains = [before - sse(run([i], 1).output) for i in range(tiles)]
    assert any(abs(g) > 1e-2 for g in gains)
    for _ in range(5):
        order = torch.randperm(tiles).tolist()
        k = int(torch.randint(1, tiles + 1, ()))
        chosen = order[:k]
        assert before - sse(run(chosen, k).output) == pytest.approx(
            sum(gains[i] for i in chosen), rel=1e-5, abs=1e-3)


def test_chunk_size_does_not_change_the_result():
    base, refiner = perturbed()
    x = torch.rand(1, 3, 256, 384)
    one, many = (restore(base, x, refiner, random_selector(0), 1.0, chunk_size=n) for n in (1, 32))
    torch.testing.assert_close(one.output, many.output)


def perturbed_paper():
    """A paper refiner whose blocks and head all act, and a base that is not the identity."""
    base, _ = perturbed()
    refiner = build_refiner("paper")
    torch.nn.init.normal_(refiner.head.weight, std=0.05)
    for block in refiner.blocks:
        torch.nn.init.constant_(block.scale1, 0.1)
        torch.nn.init.constant_(block.scale2, 0.1)
    return base, refiner


def test_paper_refiner_goes_through_the_same_routing():
    """Halo 16 crops, and each tile's result does not depend on which others are refined."""
    base, refiner = perturbed_paper()
    seen = []
    refiner.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape))
    x = torch.rand(1, 3, 256, 384)
    every = restore(base, x, refiner, pick(), budget=1.0, chunk_size=4)
    assert [tuple(shape) for shape in seen] == [(4, 6, 160, 160), (2, 6, 160, 160)]
    alone = restore(base, x, refiner, pick(4), budget=1 / 6)
    core = (..., slice(128, 256), slice(128, 256))  # tile 4: row 1, column 1
    torch.testing.assert_close(alone.output[core], every.output[core])
    assert not torch.allclose(alone.output[core], alone.y0[core])


@pytest.mark.parametrize("size", [144, 192])
def test_paper_refiner_rejects_another_crop_size(size):
    with pytest.raises(ValueError, match="160 x 160"):
        build_refiner("paper")(torch.rand(1, 6, size, size))


def test_random_selection_depends_on_seed_and_image_only():
    x, other = torch.rand(2, 1, 3, 512, 512)
    first = random_selector(0)(x, x)
    random_selector(0)(other, other)
    torch.testing.assert_close(random_selector(0)(x, x), first)
    assert not torch.equal(random_selector(1)(x, x), first)
    assert not torch.equal(random_selector(0)(other, other), first)


def test_budget_needs_a_refiner_and_a_selector():
    x = torch.rand(1, 3, 128, 128)
    with pytest.raises(ValueError, match="refiner and a selector"):
        restore(Base(), x, budget=1.0)


def test_refine_settings_come_from_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: test\n")
    assert load_config(str(path)).refine.taper == 8
    assert load_config(str(path), ["refine.taper=4"]).refine.taper == 4
    with pytest.raises(ValueError, match="taper"):
        load_config(str(path), ["refine.taper=-1"])
