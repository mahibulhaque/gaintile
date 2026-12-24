# Architecture

```
config ──> data.pairs ──> data.samples ──> training ──> loop ──> checkpoint
                │                             │
                └──────> evaluation <─────────┘
                             │
                          pipeline ──> geometry <── models.base
                             │    └──> selectors ──> models.base, models.scorer
                          metrics
```

| Module | Holds | What callers need to know |
| --- | --- | --- |
| `pipeline` | `restore(base, x, refiner, selector, budget)` | Full image in, `Restoration` out. The main test seam. |
| `geometry` | thumbnail pooling, coarse-map sampling, tiles, gather, taper, write-back | A crop reads exactly what the full image reads there. Padding is reflected and never written back. |
| `selectors` | `random` and `learned` selection | A selector maps `(x, y0)` to one score per tile. |
| `models/refiner` | the 3,651-parameter probe | Takes `x` and `y0` crops, returns a residual; `halo` sizes the crop. |
| `models/scorer` | the 1,201-parameter scorer (1,297 with `coarse_stats`) | `tile_inputs` builds one row per tile from `Base.features` and the image; calling it scores rows. |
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
| Paper refiner | `models/refiner` | Another module with its own `halo`. |
| Training refiners and scorer | new training modules | Build a `TrainingRun` and pass it to `loop.fit`. |
| Gain cache, oracle, other selectors | `gains`, `selectors` | New module; additions. |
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
- **The refiner reads the unclipped `y0`**, as it will in training, where losses use unclipped
  values. The output is clipped once, after write-back, so unselected tiles equal clipped `y0`.
- **Right edge.** Widths that are not a multiple of 128 are padded like the bottom row.
- **Scorer statistics** use BT.601 luminance. The Laplacian mirrors at image borders. A
  difference belongs to the tile of its left or top pixel. The statistics are not normalised.
- **Learned selection runs the base trunk a second time**, because a selector sees only
  `(x, y0)`. Latency measurements include that cost.
- **`scorer_inputs`** is passed to `Scorer` by its caller. No command line builds one yet.
- **Random selection** is a function of (seed, image), so evaluation order and GPU count do not
  change it.
- **`refine.taper` and `refine.chunk_size`** are passed to `restore` by its caller. No command
  line refines yet.
- **No random state in checkpoints.** Nothing random is carried between steps.
- **Weight decay** is PyTorch's AdamW default, 0.01. The spec does not set one.
