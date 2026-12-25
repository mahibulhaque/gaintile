import json
from pathlib import Path

import torch

from gaintile.preflight import preflight, project


def test_projection_counts_validation_evaluation_and_both_gpus():
    hours = project(step_seconds=0.36, val_seconds=36, eval_seconds_per_image=3.6, steps=20000,
                    val_every=2000, eval_images=500, gpus=2, session_hours=11)
    assert hours == {"training_hours": 2.1, "full_evaluation_hours": 0.5,
                     "session_hours_total": 2.6, "gpu_hours_total": 5.2, "training_sessions": 1}


def test_preflight_checks_resume_and_leaves_the_real_run_untouched(config):
    report = preflight(config, steps=4, eval_images=2)
    out = Path(config.out_dir)
    assert report["resume_ok"]
    assert report["seconds_per_step"] > 0
    assert (report["peak_training_memory_gb"] is None) == (not torch.cuda.is_available())
    assert json.loads((out / "preflight.json").read_text()) == report
    assert not (out / "last.pt").exists()
