"""The loop must drive any training run, not only the base: here, fitting a line."""

import torch
from torch import nn

from gaintile import checkpoint
from gaintile.loop import TrainingRun, fit


class _Points:
    def __getitem__(self, position):
        x = torch.tensor([(position % 7) / 7])
        return {"x": x, "y": 3 * x + 1}


def _line(device):
    model = nn.Linear(1, 1).to(device)

    def validate(rank, world):
        x = torch.linspace(0, 1, 5, device=device)[:, None]
        error = float((model(x) - (3 * x + 1)).pow(2).mean())
        return {"mse": error}, -error

    return TrainingRun(model=model, samples=_Points(), batch_size=4, validate=validate,
                 predict=lambda net, batch: net(batch["x"]),
                 loss=lambda prediction, batch: (prediction - batch["y"]).pow(2).mean())


def test_loop_trains_and_resumes_any_model(config, tmp_path):
    config.out_dir = str(tmp_path / "whole")
    assert fit(config, _line) == 6
    config.out_dir = str(tmp_path / "parts")
    assert fit(config, _line, stop_after=2) == 2
    assert fit(config, _line) == 6
    whole = checkpoint.load(tmp_path / "whole/last.pt")["model"]
    parts = checkpoint.load(tmp_path / "parts/last.pt")["model"]
    for key in whole:
        torch.testing.assert_close(whole[key], parts[key])
    assert (tmp_path / "whole/best.pt").exists()
