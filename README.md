# GainTile

Gain-supervised tile skipping for 4K image restoration. The design is in `docs/spec.md`.

**Built so far:** config, paired data, leakage-checked splits, the base network, training (mixed
precision, two GPUs, resume, time limit), evaluation and data inspection, tile geometry, the
probe and paper refiners, refiner training on the frozen base, the scorer (untrained), random and
learned selection and selective refinement through `pipeline.restore`, the crop cache, per-tile
gains, the oracle selector and the oracle curve, and the oracle study's quality metrics (LPIPS,
boundary and interior PSNR, failure cases), latency and peak memory, and the final test-set tables
(not run yet).
**Not built:** gain cache, scorer training, other
selectors, baselines.

## Run

```bash
pip install -e ".[dev]"
pytest

# end to end on fake data, CPU
python -m gaintile.data.synthetic datasets/smoke
python -m gaintile.make_splits --config configs/smoke.yaml
python -m gaintile.train       --config configs/smoke.yaml
python -m gaintile.evaluate    --config configs/smoke.yaml --checkpoint runs/smoke/best.pt
```

`python -m gaintile.complexity` prints the multiply-adds of both refiners. `refiner: probe | paper`
in a config names the size.

On 4K-Rain13K (expects `train/{input,target}` and `test/{input,target}` under `data.root`):

```bash
python -m gaintile.inspect_data --config configs/base.yaml --set data.root=/path
python -m gaintile.leakage_report --config configs/base.yaml --set data.root=/path  # check the sheets
python -m gaintile.make_splits  --config configs/base.yaml --set data.root=/path   # once, then commit
python -m gaintile.data.cache   --config configs/base.yaml --set data.root=/path  # once
python -m gaintile.data.cache   --config configs/base.yaml --check 20 --set data.root=/path
torchrun --standalone --nproc_per_node=2 -m gaintile.bench_cache --config configs/base.yaml --set data.root=/path
torchrun --standalone --nproc_per_node=2 -m gaintile.train --config configs/base.yaml --set data.root=/path
```

Training reads the crop cache in `data.cache`; set it to empty to decode full images instead.
Training continues from `out_dir/last.pt` if it exists, or from `--resume-from`.
Resuming from another folder also copies its `best.pt` and log.
Before a long run, `gaintile.preflight` checks resume on the training machine and projects the GPU
hours:

```bash
torchrun --standalone --nproc_per_node=2 -m gaintile.preflight --config configs/base.yaml --set data.root=/path
```

A refiner trains on the trained base, which stays frozen. It needs the crop cache:

```bash
torchrun --standalone --nproc_per_node=2 -m gaintile.preflight --config configs/probe.yaml --run refiner \
    --set data.root=/path base_checkpoint=runs/base/best.pt
torchrun --standalone --nproc_per_node=2 -m gaintile.train_refiner --config configs/probe.yaml \
    --set data.root=/path base_checkpoint=runs/base/best.pt
python -m gaintile.evaluate --config configs/probe.yaml --checkpoint runs/base/best.pt \
    --refiner runs/probe/best.pt --set data.root=/path
```

The oracle curve comes from any refiner checkpoint and the base it was trained on:

```bash
torchrun --standalone --nproc_per_node=2 -m gaintile.gains --config configs/probe.yaml \
    --checkpoint runs/base/best.pt --refiner runs/probe/best.pt --set data.root=/path
```

It writes the curve, the gate numbers, each gate as pass or fail and every tile's gain into
`out_dir`.

The quality tables compare the input, the base, all tiles refined and the oracle at 50% of tiles,
and the failure list ranks images from them:

```bash
pip install -e ".[metrics]"
torchrun --standalone --nproc_per_node=2 -m gaintile.quality --config configs/paper.yaml \
    --checkpoint runs/base/best.pt --refiner runs/paper/best.pt --set data.root=/path
python -m gaintile.failures --results runs/paper/quality_val.csv --method oracle50 --against all
```

Add `--view OUT_DIR` with `--config`, `--checkpoint` and `--refiner` to save a picture of each
listed image. If LPIPS runs out of memory on full images, set `metrics.lpips_tile=512`.
`notebooks/kaggle_quality.ipynb` runs this on Kaggle.

Latency and peak memory compare the base, all tiles refined and one full-frame pass of the
refiner, at batch 1, 2160 x 3840, FP16, on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m gaintile.latency --config configs/paper.yaml \
    --checkpoint runs/base/best.pt --refiner runs/paper/best.pt
```

It writes the median of 100 runs, the peak memory and the chunk size to `latency.json` in
`out_dir`. For the quality of the full-frame pass, run `gaintile.quality` with `--full-frame
--fp16`. `notebooks/kaggle_latency.ipynb` does both on Kaggle.

The final tables run the test split once. `gaintile.quality` takes `--budgets 0.1 0.25 0.5 1.0
--random-seeds 5 --split test --final`, `gaintile.latency` takes the same `--budgets`, and
`gaintile.report` puts both beside the published numbers. `notebooks/kaggle_final.ipynb` does all
of it on Kaggle.

On Kaggle, use `notebooks/kaggle_leakage.ipynb` for the splits, then
`notebooks/kaggle_build_cache.ipynb`, `notebooks/kaggle_train_base.ipynb`,
`notebooks/kaggle_train_probe.ipynb`, `notebooks/kaggle_oracle_curve.ipynb` and
`notebooks/kaggle_train_paper.ipynb`. The last one trains the paper refiner (`configs/paper.yaml`)
over as many sessions as it needs, then reports Gates 1 and 2.
