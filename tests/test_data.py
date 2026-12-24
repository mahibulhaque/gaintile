import pytest
import torch

from gaintile.data.pairs import list_pairs, load_split, make_splits
from gaintile.data.samples import TileSamples
from gaintile.loop import StepBatches


def test_splits_are_disjoint_and_reproducible():
    stems = [str(i) for i in range(100)]
    sizes = {"train": 60, "scorer": 20, "val": 20}
    first = make_splits(stems, sizes, seed=3)
    assert first == make_splits(list(reversed(stems)), sizes, seed=3)
    used = [s for names in first["splits"].values() for s in names]
    assert len(used) == len(set(used)) == 100
    assert first["leakage_checked"] is False


def test_unmatched_files_are_an_error(config, tmp_path):
    (tmp_path / "data/train/input/00000.png").unlink()
    with pytest.raises(ValueError, match="unmatched"):
        load_split(config.data, "train")


def test_a_sample_depends_only_on_seed_and_position(config):
    pairs = load_split(config.data, "train")
    a, b = TileSamples(pairs, 128, 2, seed=0), TileSamples(pairs, 128, 2, seed=0)
    b[11]  # reading something else first must not change position 7
    for key, value in a[7].items():
        torch.testing.assert_close(value, b[7][key])


def test_ranks_split_each_step_and_resume_skips_done_steps():
    r0 = list(StepBatches(2, rank=0, world=2, start=0, steps=3))
    r1 = list(StepBatches(2, rank=1, world=2, start=0, steps=3))
    assert sorted(sum(r0 + r1, [])) == list(range(12))
    assert list(StepBatches(2, rank=1, world=2, start=2, steps=3)) == r1[2:]
