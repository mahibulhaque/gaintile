import json

import pytest

from gaintile.config import load_config
from gaintile.data.pairs import make_splits
from gaintile.data.synthetic import write_dataset


@pytest.fixture
def config(tmp_path):
    """A complete experiment on tiny fake data."""
    root = tmp_path / "data"
    write_dataset(str(root), train=8, test=2, height=160, width=192)
    splits = tmp_path / "splits.json"
    stems = [f"{i:05d}" for i in range(8)]
    splits.write_text(json.dumps(make_splits(stems, {"train": 5, "scorer": 1, "val": 2}, seed=0)))
    (tmp_path / "config.yaml").write_text("name: test\n")
    return load_config(str(tmp_path / "config.yaml"), [
        f"out_dir={tmp_path}/run", f"data.root={root}", f"data.splits={splits}",
        "data.crops_per_image=2", "data.images_per_gpu=2", "data.workers=0",
        "train.steps=6", "train.val_every=3", "train.log_every=1"])
