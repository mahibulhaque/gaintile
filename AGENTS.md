# Instructions for coding agents

Read `docs/spec.md`, `CONTEXT.md` and `docs/architecture.md` first.

- `pytest` must pass before a change is done. Test through `pipeline.restore` where possible.
- Never use the test split to make a choice. It opens only with `evaluate --split test --final`.
- Every method is measured with `gaintile.evaluation` and `gaintile.metrics`.
- Tensors are N, C, H, W, **RGB**, floats in [0, 1].
- Randomness in training data must stay a function of (seed, sample position).
- One YAML file per experiment. New settings go in `config.py`.
- Never commit data, checkpoints or run folders. Do commit the split manifest.
- Do not copy code from C2SSM or UDR-Mixer: neither repository contains a license file.
