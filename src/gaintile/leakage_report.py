"""Spec stage 1: which clean backgrounds are shared, with counts and examples to check by eye."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import Config, load_config
from .data.leakage import METHOD, Scan, find_matches, group, plan_splits, scan

THRESHOLDS = (0.90, 0.92, 0.95, 0.98, 0.999)
_TILE = (480, 270)


def _name(scanned: Scan, index: int) -> str:
    return f"{scanned.splits[index]}/{scanned.stems[index]}"


def _sheet(scanned: Scan, rows: list, path: Path):
    """One row per (indices, caption), the clean targets side by side."""
    width, height = _TILE
    columns = max(len(indices) for indices, _ in rows)
    sheet = Image.new("RGB", (columns * width, len(rows) * (height + 16)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (indices, caption) in enumerate(rows):
        top = row * (height + 16)
        draw.text((4, top + 2), caption, fill="black")
        for column, index in enumerate(indices):
            with Image.open(scanned.paths[index]) as image:
                sheet.paste(image.convert("RGB").resize(_TILE), (column * width, top + 16))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def _counts(scanned: Scan, matches: list, threshold: float) -> dict:
    is_test = scanned.splits == "test"
    kinds = {"train_train": 0, "train_test": 0, "test_test": 0}
    for match in matches:
        if match.similarity >= threshold:
            tests = int(is_test[match.a]) + int(is_test[match.b])
            kinds[("train_train", "train_test", "test_test")[tests]] += 1
    groups = group(len(scanned.stems), matches, threshold)
    shared = [members for members in groups if len(members) > 1]
    dropped = sum(sum(~is_test[members]) for members in groups if is_test[members].any())
    return {"threshold": threshold, **{f"{kind}_pairs": n for kind, n in kinds.items()},
            "shared_backgrounds": len(shared),
            "largest_group": max((len(members) for members in groups), default=0),
            "train_images_dropped": int(dropped)}


def report(cfg: Config, examples: int = 6) -> dict:
    out = Path(cfg.out_dir)
    scanned = scan(cfg.data, out / "signatures.npz")
    chosen = cfg.data.leakage_threshold
    thresholds = sorted({*THRESHOLDS, chosen})
    matches = find_matches(scanned, thresholds[0])
    is_test = scanned.splits == "test"
    rng = np.random.default_rng(cfg.train.seed)

    def sample(candidates: list) -> list:
        picked = rng.permutation(len(candidates))[:examples]
        return sorted((candidates[i] for i in picked), key=lambda m: -m.similarity)

    # Sheets for choosing the threshold show training pairs only: test must not drive a choice.
    shown = []
    bounds = [*thresholds, 1.01]
    for low, high in zip(bounds, bounds[1:]):
        band = [m for m in matches
                if low <= m.similarity < high and not (is_test[m.a] or is_test[m.b])]
        if band:
            sheet = f"train_from_{low:g}.png"
            shown.append((sheet, sample(band)))
    across = sample([m for m in matches
                     if m.similarity >= chosen and is_test[m.a] != is_test[m.b]])
    if across:
        shown.append(("train_test.png", across))
    example_rows = []
    for sheet, picked in shown:
        _sheet(scanned, [((m.a, m.b), f"{_name(scanned, m.a)} | {_name(scanned, m.b)}  "
                                      f"{m.similarity:.4f}") for m in picked], out / "sheets" / sheet)
        example_rows += [{"sheet": sheet, "a": _name(scanned, m.a), "b": _name(scanned, m.b),
                          "similarity": round(m.similarity, 4)} for m in picked]

    largest = max(group(len(scanned.stems), matches, chosen), key=len)
    members = [i for i in largest if not is_test[i]][:8]
    if len(members) > 1:
        _sheet(scanned, [(members, f"largest group: {len(largest)} images")],
               out / "sheets" / "largest_group.png")

    try:  # a threshold that cannot be split must still leave a report to judge it by
        sizes = plan_splits(scanned, matches, cfg.data, cfg.train.seed)["leakage"]["sizes"]
    except ValueError as error:
        sizes = {"error": str(error)}

    result = {
        "images": {"train": int((~is_test).sum()), "test": int(is_test.sum())},
        "method": METHOD,
        "threshold": chosen,
        "counts": [_counts(scanned, matches, threshold) for threshold in thresholds],
        "final_sizes": sizes,
        "examples": example_rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "leakage_report.json").write_text(json.dumps(result, indent=2))
    (out / "leakage_report.md").write_text(_markdown(result))
    return result


def _table(rows: list[dict]) -> list[str]:
    if not rows:
        return ["None."]
    head = list(rows[0])
    return [" | ".join(["", *head, ""]).strip(), "|" + " --- |" * len(head),
            *(" | ".join(["", *(str(row[key]) for key in head), ""]).strip() for row in rows)]


def _markdown(result: dict) -> str:
    images, sizes = result["images"], result["final_sizes"]
    return "\n".join([
        "# Stage 1: leakage check", "",
        f"Compared {images['train']} training and {images['test']} test clean targets.", "",
        "## Matching method", "",
        f"{result['method']}. Threshold used for the splits: {result['threshold']}.",
        "Crops, zooms and shifts of the same scene are not detected.", "",
        "## Counts", "", *_table(result["counts"]), "",
        "## Final split sizes", "", *_table([sizes]), "",
        "## Examples", "",
        "The image sheets are in the Kaggle output (`sheets/`); dataset images are not committed.",
        "", *_table(result["examples"]), ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Report shared backgrounds; writes no splits")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    report(cfg)
    print((Path(cfg.out_dir) / "leakage_report.md").read_text())


if __name__ == "__main__":
    main()
