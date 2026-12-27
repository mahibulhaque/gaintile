"""The final tables: budgets, random selection, latency at a budget and the report."""

import csv
import json

import pytest
import torch
import yaml

from gaintile import checkpoint
from gaintile.config import RefineConfig, to_dict
from gaintile.failures import main as failures_main
from gaintile.gains import image_oracle
from gaintile.latency import main as latency_main
from gaintile.models.base import Base
from gaintile.models.refiner import ProbeRefiner
from gaintile.pipeline import restore
from gaintile.quality import main as quality_main
from gaintile.quality import method_images
from gaintile.report import main as report_main
from gaintile.selectors import oracle_selector, random_selector


def perturbed():
    torch.manual_seed(0)
    base, refiner = Base(), ProbeRefiner()
    torch.nn.init.normal_(base.head.weight, std=0.5)
    torch.nn.init.normal_(refiner.head.weight, std=0.05)
    return base.eval(), refiner.eval()


@pytest.mark.parametrize("height, width", [(384, 512), (200, 320)])
def test_every_selected_image_is_what_the_pipeline_returns(height, width):
    base, refiner = perturbed()
    x, t = torch.rand(1, 3, height, width), torch.rand(3, height, width)
    gains = image_oracle(base, refiner, x, t, RefineConfig())["gains"]
    budgets = (0.25, 0.5)
    images = list(method_images(base, refiner, x, t, RefineConfig(), budgets=budgets,
                                random_seeds=2))
    selected = [image for method, image in images if method not in ("input", "base", "all")]
    expected = [restore(base, x, refiner, selector, budget).output[0]
                for budget in budgets
                for selector in (oracle_selector(gains), random_selector(0), random_selector(1))]
    assert len(selected) == len(expected)
    for image, output in zip(selected, expected):
        torch.testing.assert_close(image, output, atol=1e-5, rtol=0)


def test_commands_write_the_final_tables(config, tmp_path):
    base, refiner = perturbed()
    checkpoint.save(tmp_path / "base.pt", {"model": base.state_dict()})
    checkpoint.save(tmp_path / "refiner.pt", {"model": refiner.state_dict()})
    (tmp_path / "probe.yaml").write_text(yaml.safe_dump(to_dict(config)))
    models = ["--config", str(tmp_path / "probe.yaml"), "--checkpoint", str(tmp_path / "base.pt"),
              "--refiner", str(tmp_path / "refiner.pt")]
    budgets = ["--budgets", "0.5", "1.0"]
    out = tmp_path / "run"

    quality_main([*models, *budgets, "--random-seeds", "2", "--no-lpips",
                  "--split", "test", "--final"])
    quality = json.loads((out / "quality_test.json").read_text())
    methods = quality["methods"]
    assert list(methods) == ["input", "base", "all", "oracle50", "random50",
                             "oracle100", "random100"]
    assert methods["oracle100"] == methods["random100"] == methods["all"]
    assert (quality["images"], quality["random_seeds"]) == (2, 2)
    with open(out / "quality_test.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2 * 7

    failures_main(["--results", str(out / "quality_test.csv"), *models, "--method", "oracle100",
                   "--against", "random50", "--count", "1", "--split", "test", "--final",
                   "--view", str(tmp_path / "view")])
    assert len(list((tmp_path / "view").glob("01_*.png"))) == 1

    latency_main([*models, *budgets, "--runs", "2", "--warmup", "1",
                  "--height", "160", "--width", "192"])
    latency = json.loads((out / "latency.json").read_text())
    assert list(latency["methods"]) == ["base", "tiles50", "all", "full_frame"]

    report_main(["--quality", str(out / "quality_test.json"),
                 "--latency", str(out / "latency.json"), "--out", str(out / "final.md")])
    text = (out / "final.md").read_text(encoding="utf-8")
    assert "# Final tables: test split, 2 images" in text
    for part in ("| random50 |", "| tiles50 |", "UDR-Mixer", "## Peak memory"):
        assert part in text


def test_view_refuses_a_method_without_one_picture():
    with pytest.raises(SystemExit):
        failures_main(["--results", "x", "--method", "random50", "--view", "v",
                       "--config", "x", "--checkpoint", "x", "--refiner", "x"])
