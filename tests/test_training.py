import pytest
import torch

from gaintile import checkpoint
from gaintile.config import load_config
from gaintile.evaluation import main as evaluate_main
from gaintile.training import train


def test_resumed_run_matches_uninterrupted_run(config, tmp_path):
    config.out_dir = str(tmp_path / "whole")
    assert train(config) == 6
    config.out_dir = str(tmp_path / "parts")
    assert train(config, stop_after=2) == 2
    assert train(config) == 6
    whole = checkpoint.load(tmp_path / "whole/last.pt")["model"]
    parts = checkpoint.load(tmp_path / "parts/last.pt")["model"]
    for key in whole:
        torch.testing.assert_close(whole[key], parts[key])


def test_resume_refuses_a_different_schedule(config):
    train(config, stop_after=1)
    config.data.crops_per_image = 3
    with pytest.raises(ValueError, match="Cannot resume"):
        train(config)


def test_test_split_needs_explicit_flag():
    with pytest.raises(SystemExit):
        evaluate_main(["--config", "unused", "--checkpoint", "unused", "--split", "test"])


def test_unknown_config_key_is_an_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("train:\n  learning_rate: 1\n")
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(str(path))
