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
| `pipeline` | `restore(base, x, refiner, selector, budget)`, `restore_full_frame(base, x, refiner)` | Full image in, `Restoration` out. The main test seam. |
| `geometry` | thumbnail pooling, coarse-map sampling, tiles, gather, taper, write-back | A crop reads exactly what the full image reads there. Padding is reflected and never written back. |
| `selectors` | `random`, `learned` and `oracle` selection | A selector maps `(x, y0)` to one score per tile. |
| `models/refiner` | the 3,651-parameter probe and the 299,004-parameter paper refiner | `build_refiner(name)`. Takes `x` and `y0` crops, returns a residual; `halo` sizes the crop. |
| `complexity` | multiply-adds of convolutions | `conv_multiply_adds(model, input_shape)`. |
| `models/scorer` | the 1,201-parameter scorer (1,297 with `coarse_stats`) | `tile_inputs` builds one row per tile from `Base.features` and the image; calling it scores rows. |
| `models/base` | the 3,486-parameter base | Takes the pooled whole image plus crops and positions. |
| `data/pairs` | pairing, splits, image loading | The test split comes only from the test folder. |
| `data/leakage` | shared-background matching, leakage-checked manifest | Reads clean targets only. `leakage_report` is its report command. |
| `data/samples` | training samples and order | Data is a function of seed and step, so resume is exact. |
| `data/cache` | crop cache: build, check, `CachedSamples` | Same sample dictionary plus `mask`. `halo` up to 16. |
| `bench_cache` | loading speed against training steps | Run under `torchrun` on the training machine. |
| `loop` | `fit(cfg, build)` | Trains any `TrainingRun`. Refuses to resume if the schedule changed. |
| `training` | the base run and its command line | A new model is another `TrainingRun` builder. |
| `train_refiner` | the refiner run and its command line | Needs `base_checkpoint` and the crop cache. Checkpoints hold the refiner only. |
| `gains` | per-tile gains, the oracle curve and its command line | One full-budget `restore` gives all gains of an image. Gate numbers use `psnr_rgb`. |
| `evaluation` | per-image metrics, averaged | Same code for every method. |
| `metrics` | PSNR, SSIM, boundary PSNR, LPIPS | `psnr_rgb` for gates, `*_y` for published comparisons. |
| `quality` | the oracle study's table: input, base, all tiles, oracle and random selection at the budgets | One row per image and method. |
| `failures` | worst images of a method, listed and drawn | Reads the table `quality` writes. |
| `report` | the final tables and the quoted published numbers | Only formats what `quality` and `latency` wrote. |
| `latency` | time and peak memory of the base, all tiles, full frame and a share of tiles | Needs a GPU for numbers that count. On CPU it only checks the code. |

## Where the rest of the spec goes

| Work | Place | Change to existing code |
| --- | --- | --- |
| Training the scorer | a new training module | Build a `TrainingRun` and pass it to `loop.fit`. |
| Gain cache, other selectors | `gains`, `selectors` | Additions. |

## Decisions made while building this

- **Boundary strips** are the 8 pixels on each side of every internal tile edge, whatever the
  taper, so runs with different tapers compare the same pixels. Their PSNR is RGB.
- **LPIPS** is the `lpips` package with AlexNet. It runs on whole images unless
  `metrics.lpips_tile` is set, and one value applies to every method of a run.
- **Own code, C2SSM layout.** Kept from C2SSM (a BasicSR fork): one YAML per experiment,
  separate data, model, loss and metric modules, paired `input`/`target` folders. Left out:
  registries, the model wrapper class, Mamba, LMDB, and validating on the test folder.
- **Metric colour space (the spec asked to check).** The official 4K-Rain13K script defaults
  to the Y channel, 8-bit, with a 4-pixel border crop. `psnr_y` and `ssim_y` were compared with
  it on random images and matched to six decimals. Report these and `psnr_rgb`.
- **Shared backgrounds** are matched on the clean targets by thumbnail correlation
  (`data.leakage_threshold`), mirrored copies included. Crops, zooms and shifts are not detected.
  Training images grouped with a test image are dropped, and train, scorer and val then shrink in
  proportion.
- **Base training crops** are grid tiles with the crop cache, fixed when it is built, and random
  positions without it. Padded pixels of the last row are masked out of the loss.
- **The crop cache covers the train split only.** Validation reads full images.
- **The cached thumbnail is the 16-bit sum of each 8 x 8 block.** An 8-bit average would be
  rounded and the base output would differ. Records are row differences compressed with zlib.
- **Halo positions are reflected.** A cached sample with a halo passes the base the position of
  every row and column, so y0 matches what `gather` cuts from the full-image y0.
- **The refiner reads the unclipped `y0`**, as it will in training, where losses use unclipped
  values. The output is clipped once, after write-back, so unselected tiles equal clipped `y0`.
- **Right edge.** Widths that are not a multiple of 128 are padded like the bottom row.
- **Scorer statistics** use BT.601 luminance. The Laplacian mirrors at image borders. A
  difference belongs to the tile of its left or top pixel. The statistics are not normalised.
- **Learned selection runs the base trunk a second time**, because a selector sees only
  `(x, y0)`. Latency measurements include that cost.
- **The paper refiner accepts only 160 x 160 crops.** Its channel attention pools over the crop,
  so training and inference must match. Refiner training must cut its crops with
  `geometry.gather(..., refiner.halo)`, as the pipeline does. The full-frame reference skips the
  check through `refiner.full_frame`, so its attention pools over the whole image.
- **The full-frame pass is reflect-padded by the halo**, as border tiles are, and has no taper.
- **FP16 means autocast**, as in training; the weights stay float32.
- **Dense all-tiles timing ranks nothing.** It passes `restore` constant scores, so no selector's
  cost is counted. Decoding and host transfers are not timed.
- **`refiner`** is read by `train_refiner` and by `evaluate --refiner`.
- **Multiply-adds, measured against the spec's hand calculation** (convolutions only):

  | Refiner | Per tile | 510 tiles | 255 tiles |
  | --- | --- | --- | --- |
  | Probe | 73,156,608 (spec 73 million) | 37.31 billion (37) | 18.65 billion (19) |
  | Paper | 1,603,620,864 (spec 1.6 billion) | 817.85 billion (818) | 408.92 billion (409) |

  The paper refiner's gates, attention product and residual scales add about 25 million
  elementwise multiplies per tile, and LayerNorm adds more. Neither is counted.
- **`scorer_inputs`** is passed to `Scorer` by its caller. No command line builds one yet.
- **Final tables cut selected images from the all-tiles result** (`quality.only_tiles`), which
  equals `restore` because cores do not overlap. Random selection is averaged per image over
  the seeds, metric by metric, not by averaging pixels.
- **Latency at a budget** refines scattered tiles and leaves out the cost of choosing them.
- **Random selection** is a function of (seed, image), so evaluation order and GPU count do not
  change it.
- **`refine.taper` and `refine.chunk_size`** reach `restore` through `evaluation.every_tile`.
- **Refiner training applies the taper** to the core residual, so `y1` is what the pipeline
  writes. A different taper therefore means a new training run.
- **FFT L1** is the mean absolute difference of the real and imaginary parts of the
  unnormalised `rfft2` of each core, with the error at padded pixels set to zero. The spec does
  not fix the normalisation.
- **Refiner resume is tied to its base:** a checksum of the base weights is part of the schedule.
  `gaintile.gains` checks the same checksum.
- **Gains come from the clipped outputs** `restore` returns, so curve and pipeline cannot
  diverge. The curve averages per-image PSNR at the same K that `restore` uses.
- **The paper run validates every 10,000 steps** on 50 images, and the gates use the `best.pt`
  this picks. Those 50 are among the 500 validation images the gates are measured on.
- **No random state in checkpoints.** Nothing random is carried between steps.
- **Weight decay** is PyTorch's AdamW default, 0.01. The spec does not set one.
