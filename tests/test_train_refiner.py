"""Refiner training: the frozen base, the loss mask, flipping and agreement with the pipeline."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from gaintile import checkpoint
from gaintile.config import load_config, to_dict
from gaintile.data.cache import CropCache, build
from gaintile.data.pairs import load_image, load_split
from gaintile.data.samples import collate
from gaintile.evaluation import evaluate
from gaintile.evaluation import main as evaluate_main
from gaintile.gains import main as gains_main
from gaintile.geometry import gather, pool_coarse
from gaintile.losses import fft_l1
from gaintile.models.base import Base
from gaintile.models.refiner import ProbeRefiner
from gaintile.pipeline import restore
from gaintile.preflight import preflight
from gaintile.selectors import random_selector
from gaintile.train_refiner import refiner_run, train


def saved_base(path, seed=0):
    """A base that is not the identity, saved as a base run would save it."""
    torch.manual_seed(seed)
    base = Base()
    torch.nn.init.normal_(base.head.weight, std=0.5)
    checkpoint.save(path, {"model": base.state_dict()})
    return base.eval()


@pytest.fixture
def setup(config, tmp_path):
    config.data.cache = str(tmp_path / "cache")
    config.data.cache_crops = 3  # of the 4 tiles of a 160 x 192 image
    build(config, workers=0)
    config.base_checkpoint = str(tmp_path / "base.pt")
    return config, saved_base(tmp_path / "base.pt")


class Constant(torch.nn.Module):
    """A refiner with a constant residual that records what it was given."""

    halo = 8

    def forward(self, crops):
        self.seen = crops
        return torch.full_like(crops[:, :3], 0.1)


def test_training_step_matches_the_pipeline_and_mirrors_after_the_base(setup):
    config, base = setup
    run = refiner_run(config, torch.device("cpu"))
    stems = CropCache(config.data.cache).stems
    pairs = {pair.stem: pair for pair in load_split(config.data, "train")}
    origin = torch.zeros(1, 1, dtype=torch.long)
    flips = set()
    for position in range(16):
        batch = collate([run.samples[position]])
        stub = Constant()
        with torch.no_grad():
            y1, t, mask = run.predict(stub, batch)
            x = load_image(pairs[stems[run.samples.image_at(position)]].input)
            y0 = base(pool_coarse(x[None]), x[None, None], origin, origin)[0, 0]
            output = restore(base, x[None], Constant(), random_selector(0), budget=1.0).output[0]
        flip = bool(batch["flip"][0])
        flips.add(flip)

        def mirrored(values):
            return values.flip(-1) if flip else values

        tiles = batch["tiles"][0]
        torch.testing.assert_close(stub.seen, mirrored(gather(torch.cat([x, y0]), tiles, 8)))
        torch.testing.assert_close(t, mirrored(batch["t"][0]))
        assert torch.equal(mask, mirrored(batch["mask"][0]))
        valid = batch["mask"][0].expand_as(y1)
        torch.testing.assert_close(mirrored(y1).clamp(0, 1)[valid], gather(output, tiles, 0)[valid])
    assert flips == {False, True}


def test_padded_pixels_do_not_count_in_the_loss(setup):
    run = refiner_run(setup[0], torch.device("cpu"))
    t = torch.rand(1, 3, 128, 128)
    mask = torch.zeros(1, 1, 128, 128, dtype=torch.bool)
    mask[..., :112, :] = True
    y1 = t.clone()
    y1[..., 112:, :] += 1
    assert float(run.loss((y1, t, mask), {})) == pytest.approx(1e-3, rel=1e-4)


def test_fft_loss_of_a_constant_error_is_all_in_the_zero_frequency():
    # A 4 x 4 error of 0.5 has one nonzero coefficient, 8, among 4 * 3 * 2 = 24 real values.
    assert float(fft_l1(torch.full((1, 1, 4, 4), 0.5), torch.zeros(1, 1, 4, 4))) == pytest.approx(8 / 24)


def test_refiner_learns_while_the_base_stays_unchanged(setup, tmp_path):
    config, base = setup
    assert train(config) == 6
    out = tmp_path / "run"
    log = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    curve = [entry["val"] for entry in log if "val" in entry]
    alone, _ = evaluate(base, load_split(config.data, "val"), torch.device("cpu"),
                        metrics=("psnr_rgb",))
    assert len(curve) == 2
    for point in curve:
        assert point["base_psnr_rgb"] == pytest.approx(alone["output_psnr_rgb"])
    saved = checkpoint.load(out / "last.pt")["model"]
    assert saved.keys() == ProbeRefiner().state_dict().keys()
    assert saved["head.weight"].abs().sum() > 0
    assert (out / "best.pt").exists()


def test_resumed_refiner_run_is_exact_and_refuses_another_base(setup, tmp_path):
    config, _ = setup
    config.out_dir = str(tmp_path / "whole")
    train(config)
    config.out_dir = str(tmp_path / "parts")
    train(config, stop_after=2)
    train(config)
    whole = checkpoint.load(tmp_path / "whole/last.pt")["model"]
    parts = checkpoint.load(tmp_path / "parts/last.pt")["model"]
    for key in whole:
        torch.testing.assert_close(whole[key], parts[key])
    saved_base(tmp_path / "base.pt", seed=1)  # other weights in the same file
    with pytest.raises(ValueError, match="Cannot resume"):
        train(config)


def test_refiner_preflight_projects_hours(setup):
    report = preflight(setup[0], steps=4, eval_images=2, build=refiner_run)
    assert report["resume_ok"]
    assert report["gpu_hours_total"] >= 0


def test_evaluate_command_scores_base_and_refined_output(setup, tmp_path):
    config, _ = setup
    train(config)
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(to_dict(config)))
    evaluate_main(["--config", str(path), "--checkpoint", config.base_checkpoint,
                   "--refiner", str(tmp_path / "run/best.pt")])
    means = json.loads((tmp_path / "run/eval_val.json").read_text())
    assert {"input_psnr_rgb", "base_psnr_rgb", "output_psnr_rgb"} <= means.keys()


def test_paper_refiner_trains_resumes_and_reports_both_gates(setup, tmp_path, capsys):
    config, _ = setup
    config.refiner = "paper"
    train(config, stop_after=2)
    assert train(config) == 6
    path = tmp_path / "paper.yaml"
    path.write_text(yaml.safe_dump(to_dict(config)))
    gains_main(["--config", str(path), "--checkpoint", config.base_checkpoint,
                "--refiner", str(tmp_path / "run/best.pt")])
    summary = json.loads((tmp_path / "run/oracle_val.json").read_text())
    assert summary["refiner"] == "paper" and summary["gates_apply"]
    report = (tmp_path / "run/gates_val.txt").read_text()
    assert "Gate 1" in report and "Gate 2" in report
    assert report in capsys.readouterr().out


def test_paper_config_is_the_spec_run():
    configs = Path(__file__).parents[1] / "configs"
    paper, probe = (load_config(str(configs / f"{name}.yaml")) for name in ("paper", "probe"))
    assert paper.refiner == "paper" and paper.train.steps == 200000
    assert paper.data.images_per_gpu * paper.data.crops_per_image == 32  # tiles per GPU
    assert paper.data == probe.data  # same splits and crop cache


def test_refiner_training_needs_a_base(setup):
    config, _ = setup
    config.base_checkpoint = ""
    with pytest.raises(ValueError, match="base_checkpoint"):
        refiner_run(config, torch.device("cpu"))
