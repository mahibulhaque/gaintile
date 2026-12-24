"""Spec stage 0: dataset size, image sizes, disk use and decoding speed."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from .config import load_config
from .data.pairs import list_pairs, load_pair


def inspect(cfg, sample: int = 20) -> dict:
    root, report = Path(cfg.data.root), {}
    folders = {"train": (cfg.data.train_input, cfg.data.train_target),
               "test": (cfg.data.test_input, cfg.data.test_target)}
    for name, (inputs, targets) in folders.items():
        pairs = list_pairs(root / inputs, root / targets)
        sizes, formats, size_bytes = Counter(), Counter(), 0
        for pair in pairs:
            for path in (pair.input, pair.target):
                with Image.open(path) as image:  # reads the header only
                    sizes[f"{image.width}x{image.height}"] += 1
                formats[path.suffix.lower()] += 1
                size_bytes += path.stat().st_size
        report[name] = {"pairs": len(pairs), "sizes": dict(sizes), "formats": dict(formats),
                        "gigabytes": round(size_bytes / 1e9, 2)}
        if name == "train":
            step = max(1, len(pairs) // sample)
            chosen = pairs[::step][:sample]
            started = time.perf_counter()
            for pair in chosen:
                load_pair(pair)
            report["seconds_to_decode_one_pair"] = round((time.perf_counter() - started) / len(chosen), 3)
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
