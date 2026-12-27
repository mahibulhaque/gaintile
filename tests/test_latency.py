"""The full-frame reference, and latency and memory of the dense references."""

import json

import torch
import yaml

from gaintile import checkpoint
from gaintile.config import to_dict
from gaintile.latency import benchmark, main as latency_main
from gaintile.models.base import Base
from gaintile.models.refiner import PaperRefiner, ProbeRefiner
from gaintile.pipeline import restore, restore_full_frame
from gaintile.quality import main as quality_main
from gaintile.selectors import random_selector


def test_full_frame_equals_untapered_tiles_for_a_local_refiner():
    # The probe reads 4 pixels around each output pixel, less than its halo of 8.
    torch.manual_seed(0)
    base, refiner = Base(), ProbeRefiner()
    torch.nn.init.normal_(refiner.head.weight, std=0.05)
    x = torch.rand(1, 3, 160, 192)
    tiled = restore(base, x, refiner, random_selector(0), 1.0, taper=0)
    full = restore_full_frame(base, x, refiner)
    assert not torch.allclose(full.output, full.y0)
    torch.testing.assert_close(full.output, tiled.output, atol=1e-5, rtol=0)
    assert full.selected.tolist() == [0, 1, 2, 3]


def test_full_frame_runs_the_paper_refiner_on_the_whole_image():
    x = torch.rand(1, 3, 160, 192)
    result = restore_full_frame(Base(), x, PaperRefiner())
    torch.testing.assert_close(result.output, x)  # fresh weights give the identity


def test_a_method_that_does_not_fit_is_recorded_and_the_rest_are_measured():
    calls = []

    def too_big():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.\nDetails")

    results = benchmark({"big": too_big, "small": lambda: calls.append(1)},
                        torch.device("cpu"), runs=3, warmup=2)
    assert results["big"] == {"fits": False, "error": "CUDA out of memory."}
    assert results["small"]["fits"] and len(calls) == 5
    assert results["small"]["min_ms"] <= results["small"]["median_ms"] <= results["small"]["p95_ms"]
    assert results["small"]["peak_allocated_mib"] is None


def test_commands_measure_latency_and_full_frame_quality(config, tmp_path):
    checkpoint.save(tmp_path / "base.pt", {"model": Base().state_dict()})
    checkpoint.save(tmp_path / "refiner.pt", {"model": ProbeRefiner().state_dict()})
    (tmp_path / "probe.yaml").write_text(yaml.safe_dump(to_dict(config)))
    models = ["--config", str(tmp_path / "probe.yaml"), "--checkpoint", str(tmp_path / "base.pt"),
              "--refiner", str(tmp_path / "refiner.pt")]

    latency_main([*models, "--runs", "2", "--warmup", "1", "--height", "160", "--width", "192"])
    out = tmp_path / "run"
    summary = json.loads((out / "latency.json").read_text())
    assert (summary["runs"], summary["chunk_size"], summary["tiles"]) == (2, 32, 4)
    assert list(summary["methods"]) == ["base", "all", "full_frame"]
    assert all(result["fits"] for result in summary["methods"].values())

    quality_main([*models, "--no-lpips", "--full-frame"])
    quality = json.loads((out / "quality_val.json").read_text())
    assert quality["images"] == 2
    assert list(quality["methods"]) == ["input", "base", "all", "oracle50", "full_frame"]
