import pytest
import torch

from gaintile import checkpoint
from gaintile.bench_cache import bench
from gaintile.data.cache import HALO, CachedSamples, CropCache, build, check, to_sample
from gaintile.data.pairs import load_image, load_split, load_stems
from gaintile.geometry import gather, pool_coarse
from gaintile.losses import charbonnier
from gaintile.models.base import Base
from gaintile.training import train

CROPS = 3  # of the 4 tiles of a 160 x 192 image, so some are partly padding


@pytest.fixture
def cached(config, tmp_path):
    config.data.cache = str(tmp_path / "cache")
    config.data.cache_crops = CROPS
    config.data.cache_shards = 2
    build(config, workers=0)
    return config


def samples_for(cfg, **kwargs):
    return CachedSamples(CropCache(cfg.data.cache), load_stems(cfg.data, "train"),
                         cfg.data.crops_per_image, cfg.train.seed, **kwargs)


def trained_like():
    torch.manual_seed(0)
    model = Base()
    torch.nn.init.normal_(model.head.weight, std=0.5)
    return model


def full_base(model, image):
    origin = torch.zeros(1, 1, dtype=torch.long)
    return model(pool_coarse(image[None]), image[None, None], origin, origin)[0, 0]


def test_cache_holds_the_configured_crops_of_every_train_image(cached):
    cache = CropCache(cached.data.cache)
    assert cache.stems == load_stems(cached.data, "train")
    assert cache.crops == CROPS
    record = cache.read(0)
    assert record["inputs"].shape == (CROPS, 3, 160, 160)
    assert record["targets"].shape == (CROPS, 3, 128, 128)
    assert len(set(record["tiles"].tolist())) == CROPS
    assert check(cached, images=len(cache)) <= 1e-5  # raises if any stored pixel differs


@pytest.mark.parametrize("halo", [0, 8, HALO])
def test_base_output_from_a_cached_crop_equals_the_full_image(cached, halo):
    model, cache = trained_like(), CropCache(cached.data.cache)
    pairs = load_split(cached.data, "train")
    with torch.no_grad():
        for i, pair in enumerate(pairs):
            x, record = load_image(pair.input), cache.read(i)
            for flip in (False, True):
                image = x.flip(-1) if flip else x
                sample = to_sample(record, torch.arange(CROPS), halo=halo, flip=flip)
                torch.testing.assert_close(sample["coarse"], pool_coarse(image[None])[0])
                out = model(*(sample[k][None] for k in ("coarse", "x", "top", "left")))[0]
                tiles = record["tiles"]
                if flip:  # tile columns mirror with the image; compare with the unflipped crops
                    expected = full_base(model, image)
                    if halo:
                        ys, xs = sample["top"], sample["left"]
                        expected = expected[:, ys[:, :, None], xs[:, None, :]].movedim(1, 0)
                        torch.testing.assert_close(out, expected)
                    else:
                        for k in range(CROPS):
                            rows, cols = sample["mask"][k, 0].nonzero(as_tuple=True)
                            torch.testing.assert_close(
                                out[k][:, rows, cols],
                                expected[:, rows + sample["top"][k], cols + sample["left"][k]])
                elif halo:
                    torch.testing.assert_close(out, gather(full_base(model, x), tiles, halo))
                else:
                    core = gather(full_base(model, x), tiles, 0)
                    mask = sample["mask"].expand_as(core)
                    torch.testing.assert_close(out[mask], core[mask])


def test_targets_are_lossless_and_line_up_with_inputs_when_flipped(cached):
    cache = CropCache(cached.data.cache)
    record = cache.read(0)
    plain = to_sample(record, torch.arange(CROPS))
    flipped = to_sample(record, torch.arange(CROPS), flip=True)
    for key in ("x", "t", "mask", "coarse"):
        torch.testing.assert_close(flipped[key], plain[key].flip(-1))


def test_a_cached_sample_depends_only_on_seed_and_position(cached):
    a, b = samples_for(cached), samples_for(cached)
    b[11]
    for key, value in a[7].items():
        torch.testing.assert_close(value, b[7][key])


def test_the_cache_is_reproducible_and_not_overwritten(cached, tmp_path):
    first = CropCache(cached.data.cache)
    with pytest.raises(FileExistsError):
        build(cached, workers=0)
    cached.data.cache = str(tmp_path / "again")
    build(cached, workers=2)
    again = CropCache(cached.data.cache)
    assert again.identity == first.identity
    for i in range(len(first)):
        torch.testing.assert_close(first.read(i)["inputs"], again.read(i)["inputs"])


def test_a_cache_from_another_split_is_refused(cached):
    cache = CropCache(cached.data.cache)
    with pytest.raises(ValueError, match="rebuild"):
        CachedSamples(cache, cache.stems[::-1], 2, seed=0)
    with pytest.raises(ValueError, match="holds"):
        CachedSamples(cache, cache.stems, CROPS + 1, seed=0)


def test_padding_does_not_count_in_the_loss():
    prediction, target = torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 4, 4)
    target[..., 2:, :] = 1
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    mask[..., :2, :] = True
    assert float(charbonnier(prediction, target, mask=mask)) == pytest.approx(1e-3)


def test_resumed_training_from_the_cache_is_exact(cached, tmp_path):
    cached.out_dir = str(tmp_path / "whole")
    assert train(cached) == 6
    cached.out_dir = str(tmp_path / "parts")
    assert train(cached, stop_after=2) == 2
    assert train(cached) == 6
    whole = checkpoint.load(tmp_path / "whole/last.pt")["model"]
    parts = checkpoint.load(tmp_path / "parts/last.pt")["model"]
    for key in whole:
        torch.testing.assert_close(whole[key], parts[key])


def test_benchmark_reports_loading_time(cached):
    report = bench(cached, steps=2)
    assert report["loader_seconds_per_batch"] > 0
    assert report["tiles_per_gpu_batch"] == 4
