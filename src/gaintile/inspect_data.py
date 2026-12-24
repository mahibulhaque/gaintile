"""Spec stage 0: dataset size, image sizes, disk use and decoding speed."""

import argparse
import json
import resource
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from .config import load_config
from .data.pairs import list_pairs, load_pair
from .data.samples import TileSamples, collate
from .loop import StepBatches
from .losses import charbonnier
from .models.base import Base
from .geometry import POOL


def _header(path):
    with Image.open(path) as image:  # reads the header only
        return f"{image.width}x{image.height}", path.suffix.lower(), path.stat().st_size


def cache_gigabytes(images: int, height: int, width: int, crops_per_image: int) -> float:
    """Upper bound (uncompressed) for the crop cache: thumbnails, 160 px inputs, 128 px targets."""
    thumbnail = height // POOL * (width // POOL) * 3 * 2  # 16-bit block sums, so nothing is lost
    return round(images * (thumbnail + crops_per_image * (160 * 160 + 128 * 128) * 3) / 1e9, 2)


def measure_memory(cfg, pairs, batches: int = 3) -> dict:
    """Peak memory of loading a few training batches and, on a GPU, training the base on them."""
    size = cfg.data.images_per_gpu
    samples = TileSamples(pairs, cfg.data.crop, cfg.data.crops_per_image, cfg.train.seed)
    loader = DataLoader(samples, batch_sampler=list(StepBatches(size, 0, 1, 0, batches)),
                        num_workers=cfg.data.workers, collate_fn=collate)
    cuda = torch.cuda.is_available()
    model = Base().cuda() if cuda else None
    for batch in loader:
        if cuda:
            batch = {key: value.cuda() for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                y0 = model(batch["coarse"], batch["x"], batch["top"], batch["left"])
            charbonnier(y0.float(), batch["t"]).backward()

    def peak(who):  # ru_maxrss is in kilobytes on Linux
        return round(resource.getrusage(who).ru_maxrss * 1024 / 1e9, 2)

    return {"main_process_ram_gb": peak(resource.RUSAGE_SELF),
            "largest_worker_ram_gb": peak(resource.RUSAGE_CHILDREN) if cfg.data.workers else 0.0,
            "base_step_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None}


def inspect(cfg, sample: int = 20) -> dict:
    root, report = Path(cfg.data.root), {}
    pairs = {"train": list_pairs(root / cfg.data.train_input, root / cfg.data.train_target),
             "test": list_pairs(root / cfg.data.test_input, root / cfg.data.test_target)}

    # Time decoding before the header pass can warm any cache.
    chosen = pairs["train"][::max(1, len(pairs["train"]) // sample)][:sample]
    started = time.perf_counter()
    for pair in chosen:
        load_pair(pair)
    report["seconds_to_decode_one_pair"] = round((time.perf_counter() - started) / len(chosen), 3)

    for name, items in pairs.items():
        paths = [path for pair in items for path in (pair.input, pair.target)]
        sizes, formats, total = Counter(), Counter(), 0
        with ThreadPoolExecutor(32) as pool:  # mounted storage is slow one file at a time
            for n, (size, suffix, nbytes) in enumerate(pool.map(_header, paths), 1):
                sizes[size] += 1
                formats[suffix] += 1
                total += nbytes
                if n % 1000 == 0 or n == len(paths):
                    print(f"{name}: {n}/{len(paths)} files", flush=True)
        report[name] = {"pairs": len(items), "sizes": dict(sizes), "formats": dict(formats),
                        "gigabytes": round(total / 1e9, 2)}

    width, height = map(int, max(report["train"]["sizes"]).split("x"))
    images = min(cfg.data.split_sizes["train"], len(pairs["train"]))
    report["crop_cache"] = {
        "images": images, "crops_per_image": cfg.data.cache_crops,
        "uncompressed_gigabytes": cache_gigabytes(images, height, width, cfg.data.cache_crops)}
    report["memory"] = measure_memory(cfg, pairs["train"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    report = inspect(cfg)
    images = cfg.train.steps * cfg.data.images_per_gpu * 2  # two T4s
    workers = cfg.data.workers * 2
    report["hours_of_decoding_for_this_config_without_crop_cache"] = round(
        images * report["seconds_to_decode_one_pair"] / max(workers, 1) / 3600, 2)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
