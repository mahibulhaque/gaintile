"""Write the split manifest once. It refuses to overwrite, so experiments keep the same images."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .data.leakage import find_matches, plan_splits, scan


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    target = Path(cfg.data.splits)
    if target.exists():
        parser.error(f"{target} already exists; delete it by hand if you really mean to re-split")
    scanned = scan(cfg.data, Path(cfg.out_dir) / "signatures.npz")
    matches = find_matches(scanned, cfg.data.leakage_threshold)
    manifest = plan_splits(scanned, matches, cfg.data, cfg.train.seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest))
    leakage = manifest["leakage"]
    print(f"dropped {len(leakage['dropped_train'])} training images; sizes {leakage['sizes']}")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
