# Architecture

```
config ──> data.pairs ──> data.samples ──> training ──> loop ──> checkpoint
                │                             │
                └──────> evaluation <─────────┘
                             │
                          pipeline ──> models.base ──> geometry
                             │
                          metrics
```

| Module | Holds | What callers need to know |
| --- | --- | --- |
| `pipeline` | `restore(base, x)` | Full image in, `Restoration` out. The main test seam. |
| `geometry` | coarse-map sampling | A crop reads exactly what the full image reads there. |
| `models/base` | the 3,486-parameter base | Takes the pooled whole image plus crops and positions. |
| `data/pairs` | pairing, splits, image loading | The test split comes only from the test folder. |
| `data/samples` | training samples and order | Data is a function of seed and step, so resume is exact. |
| `loop` | `fit(cfg, build)` | Trains any `TrainingRun`. Refuses to resume if the schedule changed. |
| `training` | the base run and its command line | A new model is another `TrainingRun` builder. |
| `evaluation` | per-image metrics, averaged | Same code for every method. |
| `metrics` | PSNR, SSIM | `psnr_rgb` for gates, `*_y` for published comparisons. |

## Where the rest of the spec goes

| Work | Place | Change to existing code |
| --- | --- | --- |
| Crop cache, leakage groups | `data/` | New sample source with the same dictionary; grouped `make_splits`. |
| Tiling, gather, taper, write-back | `geometry` | Additions. |
| Refiners | `models/refiner` | `restore` gains a selector and a budget. |
| Training refiners and scorer | new training modules | Build a `TrainingRun` and pass it to `loop.fit`. |
| Gain cache, oracle, selectors | `gains`, `selectors` | New modules. |
| Scorer | `models/scorer` | Uses `Base.features`. |
| LPIPS, boundary PSNR, latency | `metrics`, `latency` | Additions. |

## Decisions made while building this

- **Own code, C2SSM layout.** Kept from C2SSM (a BasicSR fork): one YAML per experiment,
  separate data, model, loss and metric modules, paired `input`/`target` folders. Left out:
  registries, the model wrapper class, Mamba, LMDB, and validating on the test folder.
- **Metric colour space (the spec asked to check).** The official 4K-Rain13K script defaults
  to the Y channel, 8-bit, with a 4-pixel border crop. `psnr_y` and `ssim_y` were compared with
  it on random images and matched to six decimals. Report these and `psnr_rgb`.
- **Base training crops** are at random positions, not grid tiles. Grid tiles arrive with
  geometry, which handles the 112-row last tile.
- **No random state in checkpoints.** Nothing random is carried between steps.
- **Weight decay** is PyTorch's AdamW default, 0.01. The spec does not set one.
