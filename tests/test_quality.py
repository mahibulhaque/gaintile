"""Quality metrics, the oracle study table and the failure list."""

import csv
import json
import math

import pytest
import torch
import yaml

from gaintile import checkpoint
from gaintile.config import to_dict
from gaintile.failures import main as failures_main
from gaintile.failures import worst_cases
from gaintile.metrics import boundary_mask, boundary_psnr, tiled_distance
from gaintile.models.base import Base
from gaintile.models.refiner import ProbeRefiner
from gaintile.quality import main as quality_main


def test_boundary_strips_are_eight_pixels_each_side_of_internal_edges():
    mask = boundary_mask(256, 384)
    assert mask[:, 64].nonzero().flatten().tolist() == list(range(120, 136))
    assert mask[64].nonzero().flatten().tolist() == [*range(120, 136), *range(248, 264)]


def test_boundary_and_interior_are_scored_apart():
    target = torch.full((3, 128, 256), 0.5)
    output = target + 0.01
    output[:, :, 120:136] = 0.6  # the only internal edge is the column at 128
    boundary, interior = boundary_psnr(output, target)
    assert boundary == pytest.approx(20.0, abs=1e-4)
    assert interior == pytest.approx(40.0, abs=1e-4)
    assert math.isnan(boundary_psnr(output[:, :, :128], target[:, :, :128])[0])


def test_tiles_cover_the_image_once_and_are_weighted_by_area():
    shapes = []

    def difference(a, b):
        shapes.append(tuple(a.shape[-2:]))
        return (a - b).abs().mean()

    target, output = torch.zeros(3, 300, 500), torch.rand(3, 300, 500)
    value = tiled_distance(difference, output, target, tile=256)
    assert shapes == [(150, 250)] * 4
    assert value == pytest.approx(float(output.mean()), abs=1e-5)
    shapes.clear()
    assert tiled_distance(difference, output, target) == pytest.approx(value, abs=1e-5)
    assert shapes == [(300, 500)]


def test_worst_cases_follow_the_direction_of_the_metric():
    rows = [{"image": image, "method": method, "psnr_rgb": p, "lpips": l}
            for image, method, p, l in [
                ("a", "all", "30", "0.1"), ("b", "all", "20", "0.5"),
                ("a", "oracle50", "22", "0.4"), ("b", "oracle50", "19", "0.6")]]
    assert worst_cases(rows, "all") == [("b", 20.0), ("a", 30.0)]
    assert worst_cases(rows, "all", "lpips", count=1) == [("b", 0.5)]
    assert worst_cases(rows, "oracle50", against="all") == [("a", -8.0), ("b", -1.0)]
    with pytest.raises(ValueError, match="No rows"):
        worst_cases(rows, "base")


def test_commands_write_the_table_then_list_and_draw_the_worst(config, tmp_path, capsys):
    torch.manual_seed(0)
    base, refiner = Base(), ProbeRefiner()
    torch.nn.init.normal_(refiner.head.weight, std=0.05)
    checkpoint.save(tmp_path / "base.pt", {"model": base.state_dict()})
    checkpoint.save(tmp_path / "refiner.pt", {"model": refiner.state_dict()})
    (tmp_path / "probe.yaml").write_text(yaml.safe_dump(to_dict(config)))
    models = ["--config", str(tmp_path / "probe.yaml"), "--checkpoint", str(tmp_path / "base.pt"),
              "--refiner", str(tmp_path / "refiner.pt")]

    quality_main([*models, "--no-lpips"])
    out = tmp_path / "run"
    summary = json.loads((out / "quality_val.json").read_text())
    assert summary["images"] == 2 and summary["lpips"] is None
    assert list(summary["methods"]) == ["input", "base", "all", "oracle50"]
    assert {"psnr_rgb", "psnr_y", "ssim_y", "psnr_boundary",
            "psnr_interior"} == set(summary["methods"]["base"])
    # A fresh base is the identity.
    assert summary["methods"]["base"] == summary["methods"]["input"]
    with open(out / "quality_val.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2 * 4

    failures_main(["--results", str(out / "quality_val.csv"), *models,
                   "--count", "1", "--view", str(tmp_path / "view")])
    assert "worst 1 by psnr_rgb, oracle50" in capsys.readouterr().out
    assert len(list((tmp_path / "view").glob("01_*.png"))) == 1


def test_commands_keep_the_test_split_closed():
    with pytest.raises(SystemExit):
        quality_main(["--config", "x", "--checkpoint", "x", "--refiner", "x", "--split", "test"])
