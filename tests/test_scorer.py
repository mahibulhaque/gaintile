"""The scorer and learned selection, tested through `pipeline.restore` where possible."""

import pytest
import torch

from gaintile.config import load_config
from gaintile.models.base import Base
from gaintile.models.refiner import ProbeRefiner
from gaintile.models.scorer import Scorer, tile_statistics
from gaintile.pipeline import restore
from gaintile.selectors import learned_selector


@pytest.mark.parametrize("inputs, parameters", [("coarse", 1201), ("coarse_stats", 1297)])
def test_parameter_counts_match_spec(inputs, parameters):
    assert sum(p.numel() for p in Scorer(inputs).parameters()) == parameters


@pytest.mark.parametrize("inputs", ["coarse", "coarse_stats"])
def test_pipeline_returns_scores_and_refines_the_k_highest(inputs):
    torch.manual_seed(0)
    x = torch.rand(1, 3, 2160, 3840)
    result = restore(Base(), x, ProbeRefiner(), learned_selector(Base(), Scorer(inputs)),
                     budget=0.1)
    assert result.scores.shape == (510,)
    assert result.scores.unique().numel() > 1
    assert result.selected.tolist() == result.scores.topk(51).indices.tolist()


def test_a_tile_is_scored_from_its_own_features_in_row_major_order():
    local = torch.zeros(1, 24, 20, 48)  # a 160 x 384 image: 2 rows, 3 columns
    local[..., 16:, 32:] = 1.0          # only the partial bottom-right tile
    rows = Scorer().tile_inputs(local, torch.full((1, 24, 1, 1), 7.0), torch.zeros(1, 3, 160, 384))
    assert rows.shape == (1, 6, 48)
    # The partial tile averages only its 4 real rows, so it is exactly 1.
    torch.testing.assert_close(rows[0, :, :24], torch.tensor([0., 0, 0, 0, 0, 1])[:, None].expand(6, 24))
    torch.testing.assert_close(rows[0, :, 24:], torch.full((6, 24), 7.0))


def test_statistics_use_valid_pixels_only():
    # A checkerboard has the same detail at every pixel, so any padding would change a tile.
    height, width = 160, 200
    board = (torch.arange(height)[:, None] + torch.arange(width)) % 2
    stats = tile_statistics(board.float().expand(1, 3, height, width))
    assert stats.shape == (1, 4, 2, 2)
    expected = torch.tensor([4.0, 4.0, 1.0, 1.0])[None, :, None, None].expand_as(stats)
    torch.testing.assert_close(stats, expected)


def test_statistics_order_and_direction():
    stripes = (torch.arange(128) % 2).float().expand(1, 3, 128, 128)  # changes left to right
    torch.testing.assert_close(tile_statistics(stripes).flatten(), torch.tensor([2.0, 2.0, 1.0, 0.0]))


def test_scorer_inputs_config_option(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("name: test\n")
    assert load_config(str(path)).scorer_inputs == "coarse"
    assert load_config(str(path), ["scorer_inputs=coarse_stats"]).scorer_inputs == "coarse_stats"
    with pytest.raises(ValueError, match="scorer_inputs"):
        load_config(str(path), ["scorer_inputs=fine"])
    with pytest.raises(ValueError, match="scorer inputs"):
        Scorer("fine")
