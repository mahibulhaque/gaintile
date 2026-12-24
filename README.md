# GainTile

Gain-supervised tile skipping for 4K image restoration. The design is in `docs/spec.md`.

**Built so far:** config, paired data, leakage-checked splits, the base network, training (mixed
precision, two GPUs, resume, time limit), evaluation and data inspection, tile geometry, the
probe and paper refiners, the scorer (untrained), random and learned selection and selective
refinement through `pipeline.restore`.
**Not built:** refiner training, gain cache, oracle, scorer training, other
selectors, crop cache, LPIPS, latency, baselines. No result on real data exists yet.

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
torchrun --standalone --nproc_per_node=2 -m gaintile.train --config configs/base.yaml --set data.root=/path
```

Training continues from `out_dir/last.pt` if it exists, or from `--resume-from`.
On Kaggle, use `notebooks/kaggle_leakage.ipynb` for the splits, then
`notebooks/kaggle_train_base.ipynb`.
