"""Gains and the oracle curve, checked against what `pipeline.restore` returns."""

import json

import pytest
import torch
import yaml

from gaintile import checkpoint
from gaintile.config import RefineConfig, to_dict
from gaintile.data.pairs import load_split
from gaintile.evaluation import evaluate, every_tile
from gaintile.gains import gate_report, image_oracle, tile_sse
from gaintile.gains import main as gains_main
from gaintile.metrics import psnr_rgb
from gaintile.models.base import Base
from gaintile.models.refiner import ProbeRefiner
from gaintile.pipeline import restore
from gaintile.selectors import oracle_selector


def perturbed():
    """A base and refiner that both change the image."""
    torch.manual_seed(0)
    base, refiner = Base(), ProbeRefiner()
    torch.nn.init.normal_(base.head.weight, std=0.5)
    torch.nn.init.normal_(refiner.head.weight, std=0.05)
    return base.eval(), refiner.eval()


class Constant(torch.nn.Module):
    """A refiner that adds 0.1 everywhere."""

    halo = 8

    def forward(self, crops):
        return torch.full_like(crops[:, :3], 0.1)


@pytest.mark.parametrize("height, width", [(384, 512), (200, 320)])
def test_every_point_of_the_curve_matches_the_pipeline(height, width):
    base, refiner = perturbed()
    x, t = torch.rand(1, 3, height, width), torch.rand(3, height, width)
    result = image_oracle(base, refiner, x, t, RefineConfig())
    tiles = len(result["gains"])
    assert result["curve"].shape == (tiles + 1,)
    for k in range(tiles + 1):
        output = restore(base, x, refiner, oracle_selector(result["gains"]), k / tiles).output[0]
        assert float(result["curve"][k]) == pytest.approx(psnr_rgb(output, t), abs=1e-4)
    every = restore(base, x, refiner, oracle_selector(result["gains"]), 1.0).output[0]
    assert float(result["curve"][-1]) == pytest.approx(psnr_rgb(every, t), abs=1e-4)


def test_gains_can_be_negative_and_the_oracle_takes_the_best_first():
    x = torch.full((1, 3, 128, 256), 0.5)
    t = x[0].clone()
    t[..., :128] = 0.7  # adding 0.1 helps the left tile and hurts the right one
    result = image_oracle(Base(), Constant(), x, t, RefineConfig(taper=0))
    values = 3 * 128 * 128
    assert result["gains"].tolist() == pytest.approx([0.03 * values, -0.01 * values], rel=1e-4)
    none, best, both = result["curve"].tolist()
    assert best > both > none
    chosen = restore(Base(), x, Constant(), oracle_selector(result["gains"]), 0.5)
    assert chosen.selected.tolist() == [0]


def test_tile_errors_ignore_padding():
    sse = tile_sse(torch.ones(3, 200, 320), torch.zeros(3, 200, 320))
    sizes = [(h, w) for h in (128, 72) for w in (128, 128, 64)]
    assert sse.tolist() == [3 * h * w for h, w in sizes]


@pytest.mark.parametrize("g, share, first, second, following", [
    (1.5, 0.95, "PASS", "PASS", "train the scorer"),
    (1.5, 0.78, "PASS", "FAIL", "stop the routing method"),
    (0.9, 0.95, "FAIL", "PASS", "fix or enlarge the refiner"),
])
def test_each_gate_is_reported_as_pass_or_fail_with_its_number(g, share, first, second,
                                                               following):
    summary = {"split": "val", "images": 500, "refiner": "paper", "taper": 8, "gates_apply": True,
               "base_psnr_rgb": 25.0, "all_tiles_psnr_rgb": 25.0 + g,
               "oracle_psnr_rgb": {"50%": 25.0 + share * g}, "G_db": g, "share_of_G_at_50%": share,
               "gate_1": {"needs": "G >= 1.0 dB", "pass": first == "PASS"},
               "gate_2": {"needs": "share >= 0.9", "pass": second == "PASS"}}
    lines = gate_report(summary).splitlines()
    assert lines[2] == f"Gate 1 (G >= 1.0 dB): {first}, G = {g:.4f} dB"
    assert lines[3] == f"Gate 2 (share >= 0.9): {second}, share of G kept at 50% = {share:.4f}"
    assert following in lines[4]


@pytest.fixture
def run(config, tmp_path):
    """Command line arguments for the oracle on the fake validation split."""
    base, refiner = perturbed()
    checkpoint.save(tmp_path / "base.pt", {"model": base.state_dict()})
    checkpoint.save(tmp_path / "refiner.pt",
                    {"model": refiner.state_dict(), "schedule": {"base": checkpoint.checksum(base)}})
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(to_dict(config)))
    arguments = ["--config", str(path), "--checkpoint", str(tmp_path / "base.pt"),
                 "--refiner", str(tmp_path / "refiner.pt")]
    return config, base, refiner, arguments


def test_command_writes_the_curve_and_gate_numbers(run, tmp_path):
    config, base, refiner, arguments = run
    gains_main(arguments)
    out = tmp_path / "run"
    summary = json.loads((out / "oracle_val.json").read_text())
    means, _ = evaluate(base, load_split(config.data, "val"), torch.device("cpu"),
                        metrics=("psnr_rgb",), refine=every_tile(refiner, config.refine))
    assert summary["images"] == 2
    assert summary["all_tiles_psnr_rgb"] == pytest.approx(means["output_psnr_rgb"], abs=1e-4)
    assert summary["base_psnr_rgb"] == pytest.approx(means["base_psnr_rgb"], abs=1e-4)
    assert summary["G_db"] == pytest.approx(means["output_psnr_rgb"] - means["base_psnr_rgb"],
                                            abs=1e-4)
    assert max(summary["curve_error_db"].values()) < 1e-4
    assert "share_of_G_at_50%" in summary and not summary["gates_apply"]
    assert len((out / "oracle_val_curve.csv").read_text().splitlines()) == 1 + 5  # K = 0..4
    assert (out / "oracle_val_images.csv").exists() and (out / "gains_val.npz").exists()


def test_command_refuses_another_base(run, tmp_path):
    *_, arguments = run
    other = Base()
    torch.nn.init.normal_(other.head.weight, std=0.1)
    checkpoint.save(tmp_path / "base.pt", {"model": other.state_dict()})
    with pytest.raises(ValueError, match="another base"):
        gains_main(arguments)


def test_command_keeps_the_test_split_closed(run):
    *_, arguments = run
    with pytest.raises(SystemExit):
        gains_main([*arguments, "--split", "test"])
