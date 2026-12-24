"""Write the split manifest once. It refuses to overwrite, so experiments keep the same images."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .data.pairs import list_pairs, make_splits


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    target = Path(cfg.data.splits)
    if target.exists():
        parser.error(f"{target} already exists; delete it by hand if you really mean to re-split")
    root = Path(cfg.data.root)
    stems = [p.stem for p in list_pairs(root / cfg.data.train_input, root / cfg.data.train_target)]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(make_splits(stems, cfg.data.split_sizes, cfg.train.seed)))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
