import json
import shutil

import numpy as np
import pytest
from PIL import Image

from gaintile.data.leakage import find_matches, group, scan
from gaintile.data.pairs import make_splits
from gaintile.leakage_report import main as report_main
from gaintile.make_splits import main as make_splits_main


@pytest.fixture
def shared(config, tmp_path):
    """Training 1 is a dimmed copy of 0, training 2 a mirrored copy, test 0 a copy of 3."""
    train, test = tmp_path / "data/train/target", tmp_path / "data/test/target"
    original = np.asarray(Image.open(train / "00000.png"))
    Image.fromarray((original * 0.7 + 20).astype(np.uint8)).save(train / "00001.png")
    Image.fromarray(original[:, ::-1].copy()).save(train / "00002.png")
    shutil.copy(train / "00003.png", test / "00000.png")
    config.data.split_sizes = {"train": 5, "scorer": 1, "val": 2}
    return config


def _cli(config, tmp_path):
    (tmp_path / "shared.yaml").write_text(
        "data:\n  split_sizes: {train: 5, scorer: 1, val: 2}\n")
    return ["--config", str(tmp_path / "shared.yaml"), "--set", f"data.root={config.data.root}",
            f"data.splits={tmp_path}/checked.json", f"out_dir={tmp_path}/leakage"]


def test_copies_are_grouped_and_nothing_else(shared):
    scanned = scan(shared.data)
    groups = group(len(scanned.stems), find_matches(scanned, 0.95), 0.95)
    found = {frozenset(f"{scanned.splits[i]}/{scanned.stems[i]}" for i in members)
             for members in groups if len(members) > 1}
    assert found == {frozenset({"train/00000", "train/00001", "train/00002"}),
                     frozenset({"train/00003", "test/00000"})}


def test_manifest_keeps_backgrounds_together_and_drops_test_matches(shared, tmp_path):
    make_splits_main(_cli(shared, tmp_path))
    manifest = json.loads((tmp_path / "checked.json").read_text())
    splits = manifest["splits"]
    assert manifest["leakage_checked"] is True
    assert manifest["leakage"]["dropped_train"] == ["00003"]
    used = [stem for stems in splits.values() for stem in stems]
    assert sorted(used) == ["00000", "00001", "00002", "00004", "00005", "00006", "00007"]
    assert sum({"00000", "00001", "00002"} <= set(stems) for stems in splits.values()) == 1
    assert manifest["leakage"]["sizes"] == {"train": 4, "scorer": 1, "val": 2}


def test_report_has_method_counts_and_examples(shared, tmp_path):
    report_main(_cli(shared, tmp_path))
    result = json.loads((tmp_path / "leakage/leakage_report.json").read_text())
    at_chosen = next(row for row in result["counts"] if row["threshold"] == 0.95)
    assert at_chosen["train_train_pairs"] == 3 and at_chosen["train_test_pairs"] == 1
    assert at_chosen["train_images_dropped"] == 1
    assert result["method"] and result["examples"]
    assert (tmp_path / "leakage/sheets/train_test.png").exists()
    assert not (tmp_path / "checked.json").exists()


def test_groups_are_never_divided():
    groups = [[f"{g}-{i}" for i in range(g % 4 + 1)] for g in range(40)]
    stems = [stem for members in groups for stem in members]
    manifest = make_splits(stems, {"train": 60, "scorer": 25, "val": 15}, seed=1, groups=groups)
    for members in groups:
        assert sum(bool(set(members) & set(stems)) for stems in manifest["splits"].values()) == 1
    assert sum(map(len, manifest["splits"].values())) == 100
