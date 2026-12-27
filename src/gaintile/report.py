"""The final tables: quality, published numbers, latency and peak memory, as Markdown.

    python -m gaintile.report --quality runs/final/quality_test.json \
        --latency runs/final/latency.json --out runs/final/final_tables.md

It only formats what `gaintile.quality` and `gaintile.latency` measured. The published numbers
are quoted from `docs/related-work.md`: none was reproduced.
"""

import argparse
import json
from pathlib import Path

from .models.base import Base
from .models.refiner import build_refiner

# (method, PSNR dB, SSIM, parameters, colour space)
PUBLISHED = (
    ("R²UHD", 35.24, 0.956, "0.34M", "not confirmed"),
    ("C²SSM", 35.13, 0.956, "2.71M", "most likely Y"),
    ("UHDRes", 34.93, 0.955, "0.40M", "not confirmed"),
    ("IERR", 34.89, 0.955, "0.50M", "not confirmed"),
    ("ERR", 34.48, 0.952, "1.13M", "not confirmed"),
    ("UDR-Mixer", 34.30, 0.951, "4.90M", "Y"),
)
QUALITY = (("psnr_y", "PSNR Y", 2), ("ssim_y", "SSIM Y", 4), ("psnr_rgb", "PSNR RGB", 2),
           ("lpips", "LPIPS", 3), ("psnr_boundary", "Edge strips", 2),
           ("psnr_interior", "Interior", 2))


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def final_tables(quality: dict, latency: dict) -> str:
    methods = quality["methods"]
    names = [(key, title, digits) for key, title, digits in QUALITY if key in methods["all"]]
    ours = sum(p.numel() for model in (Base(), build_refiner(quality["refiner"]))
               for p in model.parameters())
    published = [[name, f"{psnr:.2f}", f"{ssim:.3f}", size, colour]
                 for name, psnr, ssim, size, colour in PUBLISHED]
    published.append(["GainTile, all tiles (measured here)", f"{methods['all']['psnr_y']:.2f}",
                      f"{methods['all']['ssim_y']:.3f}", f"{ours / 1e6:.2f}M", "Y"])

    def timed(value):
        return "n/a" if value is None else f"{value:.1f}"

    def row(method, result, keys):
        return [method] + ([timed(result[k]) for k in keys] if result["fits"]
                           else ["does not fit"] * len(keys))

    speed = [row(m, r, ("median_ms", "p95_ms")) for m, r in latency["methods"].items()]
    memory = [row(m, r, ("peak_allocated_mib", "peak_reserved_mib"))
              for m, r in latency["methods"].items()]
    seeds = quality["random_seeds"]
    return "\n\n".join([
        f"# Final tables: {quality['split']} split, {quality['images']} images",
        f"Quality: {quality['device']}, {quality['precision']}. Latency and memory: "
        f"{latency['device']}, {latency['precision']}, torch {latency['torch']}. "
        f"{quality['refiner'].capitalize()} refiner, taper {quality['taper']}.",
        "## Quality",
        _table(["Method"] + [title for _, title, _ in names],
               [[method] + [f"{values[key]:.{digits}f}" for key, _, digits in names]
                for method, values in methods.items()]),
        f"Values are computed per image and then averaged. Random selection is the mean of "
        f"{seeds} seeds. `oracle` picks tiles with the clean target, so it is an upper bound "
        f"and not a method that can be deployed.",
        "## Against published numbers",
        _table(["Method", "PSNR (dB)", "SSIM", "Parameters", "Colour space"], published),
        "Quoted, not retrained. Small gaps are not meaningful where the colour space is not "
        "confirmed. GainTile trained on the leakage-checked part of the training set only. "
        "Published latency is not compared, because the hardware differs.",
        "## Latency",
        _table(["Method", "Median (ms)", "p95 (ms)"], speed),
        f"Batch {latency['batch']}, {latency['height']} x {latency['width']}, median of "
        f"{latency['runs']} runs, chunk size {latency['chunk_size']}. `tiles<percent>` is the "
        "cost of both oracle and random at that budget without the cost of choosing: the oracle "
        "needs every tile refined first. 100% is `all`.",
        "## Peak memory",
        _table(["Method", "Allocated (MiB)", "Reserved (MiB)"], memory),
    ]) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Final tables as Markdown")
    parser.add_argument("--quality", required=True, help="quality_<split>.json")
    parser.add_argument("--latency", required=True, help="latency.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    text = final_tables(json.loads(Path(args.quality).read_text()),
                        json.loads(Path(args.latency).read_text()))
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
