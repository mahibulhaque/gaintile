# GainTile: research and implementation spec

**Status:** agreed design, nothing implemented or measured yet.
**Reader:** a coding agent implementing from scratch.
**Owner context:** personal research aimed at a conference or journal paper. No deadline. Training runs on Kaggle (2 × Tesla T4, 15 GB each, 30 hours a week).

## Problem Statement

Restoring a 4K image (3840 × 2160) with a dense network spends the same compute on every region. Much of that work may add little. I want to know whether a model can find, before doing the expensive work, the few tiles where refinement will actually reduce error, and whether doing only those is faster while keeping most of the quality.

**Research question.** Given a cheap global restoration of the whole image, can a learned scorer predict the measured restoration gain of refining each tile well enough to skip most tiles?

**Claim to test.** Gain-supervised tile skipping makes 4K restoration cheaper while keeping most of the improvement of refining every tile. A supporting study measures how spatially concentrated that improvement is.

**Why score gain, not difficulty.** A tile can have a large error that the refiner cannot fix. Another can have moderate error that it fixes well. The second is the better use of compute.

### Closest prior work

| Work | What it does | How GainTile differs |
| --- | --- | --- |
| Adaptive Patch Exiting, APE (ECCV 2022, arXiv 2203.11589) | Super-resolution. A regressor predicts each layer's incremental gain per patch, and patches exit early. | A binary decision to skip a separate second pass entirely, after a shared global correction, for 4K restoration. Disjoint output cores make tile gains additive, so the oracle is exact. |
| UDR-Mixer (arXiv 2405.17074) | Dense 4K deraining. Authors of 4K-Rain13K. | Spatially selective refinement. |
| ERR, R²UHD (arXiv 2612.12809) | Lightweight UHD restoration with global context and local refinement. | Refinement runs on selected tiles only. |
| C²SSM, CoDe-SSM (arXiv 2607.29595), HiGLR (arXiv 2611.33636) | Selective or routed processing for restoration. | Selection is trained against measured post-refinement gain. |

**Predicting gain is not new by itself**, because APE already does it. The paper must present the difference as the skip-after-global-correction design and what it achieves at 4K. Before writing any related-work claim, read each paper above. Each was checked on 26 December 2026; see `docs/related-work.md`, including where the table overstates. The literature search so far was brief.

## Solution

1. **Base.** A tiny CNN looks at an 8×-downsampled copy of the whole image and predicts a smooth per-pixel gain and bias, applied to the full-resolution input.
2. **Scorer.** A small MLP scores each 128 × 128 tile.
3. **Selection.** The K highest-scoring tiles are chosen.
4. **Refiner.** A local network processes only those tiles, with surrounding context, and its residual is blended into the base output.

```mermaid
flowchart LR
    X[Full image] --> D[8x average pool] --> C[Context CNN]
    C --> A[Gain and bias maps] --> Y0[Base output y0]
    X --> Y0
    C --> S[Tile scorer] --> K[Top K indices]
    X --> R[Gather selected crops]
    Y0 --> R
    K --> R --> F[Refiner] --> W[Taper and write back] --> OUT[Output]
    Y0 --> OUT
```

## User Stories

1. As the researcher, I want the dataset size, disk use and decoding speed measured first, so that I learn about Kaggle limits before training.
2. As the researcher, I want fixed, saved data splits, so that every experiment compares the same images.
3. As the researcher, I want leakage between splits checked, so that shared backgrounds don't inflate results.
4. As the researcher, I want prepared training crops, so that 4 CPU cores don't starve 2 GPUs.
5. As the researcher, I want every run resumable, so that a 12-hour session limit costs nothing.
6. As the researcher, I want one config file per experiment, so that results are reproducible.
7. As the researcher, I want the projected GPU hours reported before a long run, so that I can spend the weekly quota deliberately.
8. As the researcher, I want the base trained and evaluated alone, so that I know what it contributes.
9. As the researcher, I want a tiny probe refiner, so that the whole pipeline is checked cheaply.
10. As the researcher, I want a 0.3M-parameter refiner, so that the paper's result rests on a competent model.
11. As the researcher, I want to switch model size by config, so that the routing code is shared.
12. As the researcher, I want the oracle quality-versus-tiles curve before training a scorer, so that I can stop early.
13. As the researcher, I want each stop gate reported as pass or fail with its numbers, so that the decision is unambiguous.
14. As the researcher, I want the scorer trained on images the refiner never saw, so that gain targets are honest.
15. As the researcher, I want to switch the scorer's inputs between coarse features and coarse features plus full-resolution statistics, so that I can test whether thin streaks matter.
16. As the researcher, I want to choose K exactly, so that compute is controlled.
17. As the researcher, I want the selected tiles drawn over the input, so that I can see what the scorer picks.
18. As the researcher, I want random, gradient-energy and predicted-error selection, so that the learned scorer has fair baselines.
19. As the researcher, I want a latency-matched dense model, so that routing is compared with simply using a smaller network.
20. As the researcher, I want an APE-style early-exit baseline, so that the closest prior work is compared directly.
21. As the researcher, I want end-to-end latency and peak memory measured, so that speed claims include routing overhead.
22. As the researcher, I want quality measured separately at tile boundaries, so that seams can't hide in the average.
23. As the researcher, I want taper widths 0, 4 and 8 compared, so that the blending choice is justified.
24. As the researcher, I want a ranking loss compared with regression, so that the training choice is justified.
25. As the researcher, I want the same study on low-light images, so that I know whether the idea holds beyond rain.
26. As a reviewer, I want all methods measured on the same hardware and metric code, so that comparisons are fair.
27. As a reviewer, I want failure cases reported, so that I know when routing does not help.
28. As the coding agent, I want exact shapes and parameter counts, so that I can verify each module.
29. As the coding agent, I want each stage to have a done condition, so that I don't move on early.

## Implementation Decisions

### Conventions

- Framework: PyTorch. Tensors are N, C, H, W. Pixels are RGB floats in [0, 1].
- Symbols: `x` input, `t` ground truth, `y0` base output, `y1` refined output.
- Core tile size 128. For 4K: 17 rows × 30 columns = **510 tiles**, indexed row-major. The last row has 112 valid image rows.
- Image height and width must be divisible by 8.
- Outputs are clipped to [0, 1] for gains and metrics. Training losses use unclipped values.

### Modules

Keep these separate: geometry (tiling, gather, taper, write-back), base, scorer, refiner, selector, pipeline, data preparation, training, evaluation. The **pipeline** takes an image, a selection rule and a budget, and returns the restored image, the selected tile indices and the per-tile scores.

### Base (the same for both model sizes)

| Step | Operation | 4K output shape | Parameters |
| --- | --- | --- | --- |
| Coarse input | 8×8 average pool of `x` | 3 × 270 × 480 | 0 |
| Stem | 3×3 conv, 3→24, SiLU | 24 × 270 × 480 | 672 |
| Three residual blocks | 3×3 depthwise, SiLU, 1×1 conv, add input | 24 × 270 × 480 | 2,520 |
| Global vector | mean of features over height and width | 24 × 1 × 1 | 0 |
| Affine head | 1×1 conv on [local, global], 48→6 | 6 × 270 × 480 | 294 |

- `gain = exp(0.5 · tanh(raw_gain))`, `bias = 0.25 · tanh(raw_bias)`.
- Upsample gain and bias bilinearly (`align_corners=False`), then `y0 = gain · x + bias`.
- Initialise the affine head to zero, so the base starts as the identity.
- **Training on crops:** the features and the global vector always come from the whole image. A crop pixel at full-image position `p` samples the coarse maps at `(p + 0.5) / 8 − 0.5`, clamped to the map.

### Scorer

- Pool the trunk features into one vector per tile: 16×16 average pooling with `ceil_mode=True` and `count_include_pad=False`, giving 24 × 17 × 30.
- Concatenate the 24-value global vector (48 inputs). MLP: 48 → 24, SiLU, 24 → 1. **1,201 parameters.**
- Config option `scorer_inputs: coarse | coarse_stats`. Default `coarse`. `coarse_stats` appends four full-resolution luminance statistics per tile, over valid pixels: mean and maximum absolute Laplacian, and mean absolute horizontal and vertical differences (52 inputs, 1,297 parameters).
- The base is frozen while the scorer trains.

### Refiner

Both sizes take 6 channels (`x` and `y0` concatenated) and return a 3-channel residual for the crop. Only the 128 × 128 core is kept. The last convolution starts at zero, so an untrained refiner changes nothing.

**Probe** (halo 8, crop 144, **3,651 parameters**): 3×3 conv 6→24 and SiLU; two residual blocks like the base's; 3×3 conv 24→3.

**Paper** (halo 16, crop 160, **299,004 parameters**):

1. Pixel-unshuffle by 2: 6 × 160 × 160 → 24 × 80 × 80.
2. 3×3 conv 24→48 (10,416 parameters).
3. 16 NAFNet blocks of width 48 (depthwise expansion 2, feed-forward expansion 2, with the standard LayerNorm, SimpleGate, simplified channel attention and learned residual scales; 17,712 parameters each).
4. 3×3 conv 48→12 (5,196 parameters).
5. Pixel-shuffle by 2: 3 × 160 × 160.

Its theoretical receptive field is wider than the halo, and channel attention pools over the crop. So training and inference must use the same crop size.

| Refiner | Multiply-adds per tile | All 510 tiles | 255 tiles |
| --- | --- | --- | --- |
| Probe | 73 million | 37 billion | 19 billion |
| Paper | 1.6 billion | 818 billion | 409 billion |

These are refiner convolutions only, calculated by hand. Measure them in code.

### Geometry

- Reflect-pad `x` and `y0` by the halo. Also pad the bottom so every core is 128 rows. Carry a valid mask so padded pixels never count in losses, gains or metrics.
- Gather only the selected crops, run them in chunks of configurable size, and write the cores back by image and tile index.
- **Taper:** on every internal tile edge, weight the residual with `0.5 · (1 − cos(π · (d + 0.5) / 8))` for distance `d` = 0…7 pixels from the edge, and 1 further in. Multiply the row and column weights. Do not taper at image borders. Every internal edge is tapered whether or not the neighbour is selected.
- `y1 = y0 + mask · residual`. Unselected pixels equal `y0`.

### Selection

- `K = round(budget · 510)`. Budgets 10%, 25%, 50% and 100% give K = 51, 128, 255, 510.
- Selectors share one interface: `oracle`, `learned`, `random` (average of 5 seeds), `gradient` (mean squared luminance gradient of the input tile), `predicted_error`.
- A score threshold is a later ablation.

### Gain and oracle

For tile `i`, over its valid core pixels and three channels:

`g_i = Σ (y0 − t)² − Σ (y1_i − t)²`

`y1_i` is `y0` with tile `i` refined and tapered. Gains can be negative. Because cores don't overlap and the refiner reads the frozen `y0`, the image's squared error for any selected set `S` is `SSE(y0) − Σ_{i∈S} g_i`. One refiner pass over all tiles therefore gives the whole oracle curve: sort by gain, accumulate, convert to PSNR per image, then average.

### Data

- **Primary:** 4K-Rain13K, synthetic, 12,500 training and 500 test pairs (from the UDR-Mixer repository, `github.com/cschenxiang/UDR-Mixer`).
  - 10,000 train the base and refiner, 2,000 train the scorer, 500 validate. The 500 test pairs are used only for final results.
  - Check for shared clean backgrounds. Keep each background within one split.
- **Stress test:** UHD-LL low-light, 2,000 training and 150 test pairs. Split training into 1,600 / 300 / 100. Train separate models.
- Prepare a crop cache: random grid tiles stored as 160 × 160 input crops (the probe uses the centre 144) and 128 × 128 targets, with their coordinates and one coarse thumbnail per image. Store lossless, packed into a few shard files, with crops per image set in config.
- Augment with horizontal flips only. For refiner training, flip after `y0` is computed, and flip the mask with it.

### Training

| Run | Data | Loss | Starting length |
| --- | --- | --- | --- |
| Base | sampled tiles with whole-image context | Charbonnier | 20,000 steps |
| Probe refiner | same, base frozen | Charbonnier + 0.05 × FFT L1 | 50,000 steps |
| Paper refiner | same, base frozen | Charbonnier + 0.05 × FFT L1 | 200,000 steps |
| Scorer | cached tile inputs and gains | smooth L1 on `g_i / s` | until validation stops improving |

- AdamW, learning rate 2e-4, cosine decay to 1e-6. Charbonnier epsilon 1e-3.
- FP16 mixed precision with gradient scaling on both GPUs (the T4 has no native bfloat16). Compute the FFT loss in float32.
- `s` is the standard deviation of gains over the scorer's training set, saved with the checkpoint.
- Refiner batches start at 32 tiles per GPU for the paper model; tune to memory.
- Step counts are starting points, not estimates of what converges. Watch the validation curve.
- Save model, optimiser, scheduler, scaler, step and random state often enough that a lost session costs under 30 minutes. Kaggle sessions are reported to end at 12 hours with 20 GB of saved output; confirm both.

### Stages

Run in order. Each is done only when its condition holds.

| Stage | Work | Done when |
| --- | --- | --- |
| 0 | Set up Kaggle; measure dataset size, decode speed, memory | A written report says how the data and crop cache will fit |
| 1 | Splits, leakage check, crop cache | Split lists are saved and the cache loads at training speed |
| 2 | Geometry, base, both refiners, scorer | All tests below pass, including parameter counts |
| 3 | Train the base | Validation PSNR of input and base reported |
| 4 | Train the probe; oracle curve | Curve produced end to end (a pipeline check, not a gate) |
| 5 | Train the paper refiner; oracle curve | **Gates 1 and 2 reported** |
| 6 | Cache gains; train the scorer | **Gate 3 reported** |
| 7 | Baselines, ablations, test-set results | Final tables produced |
| 8 | UHD-LL stress test | Same oracle and scorer tables for low light |

### Stop gates

Measured on the 500 validation images with the paper refiner. Let `G` = PSNR with all tiles refined − PSNR of the base.

1. **The refiner is useful:** `G ≥ 1 dB`.
2. **Gain is concentrated:** the oracle at 50% of tiles keeps at least `0.9 · G`.
3. **The scorer works:** the learned scorer at 50% keeps at least `0.75 · G` and beats random, gradient and predicted-error selection.

If gate 1 fails, fix or enlarge the refiner before judging routing. If gate 2 fails, stop the routing method and report the oracle study. If gate 3 fails, try `coarse_stats` and the ranking loss before stopping. Do not use the test set to decide any of these.

**Known risk.** Gate 2 is strict. If every tile had the same gain, half the tiles would remove only half the error reduction. Rain that covers the whole frame could fail it.

### Baselines and ablations

- **Dense references:** base only, and the refiner on all 510 tiles.
- **Latency-matched dense model:** the paper refiner's block type with fewer blocks, run on every tile, with block count chosen to match measured latency at 50%. Train it the same way.
- **APE-style baseline:** add output heads after blocks 4 and 8 of the paper refiner, with block 16 as the final exit, and train all three together. A small regressor predicts each tile's incremental gain at each exit and stops the tile below a threshold. Compare at equal average multiply-adds. Read the APE paper first, and describe this as an adaptation.
- **Published numbers:** quote, don't retrain. UDR-Mixer is reported at 34.30 dB with 4.90M parameters on 4K-Rain13K, ERR at 34.48 dB and C²SSM at 35.13 dB (Y channel by its metric script's default; see `docs/related-work.md`). Do not compare their latency with ours across different hardware.
- **Ablations:** scorer inputs; regression against a pairwise ranking loss within each image; exact K against a threshold; taper 0, 4 and 8 pixels (retrain the probe for each).

### Evaluation

- PSNR, SSIM and LPIPS, averaged per image. Check which colour space the UDR-Mixer evaluation script uses, and report RGB and Y-channel PSNR if it is not RGB.
- If LPIPS does not fit in memory at 4K, use the same tiled procedure for every method.
- PSNR for the strips within 8 pixels of internal tile edges, and separately for interiors.
- Latency at batch size 1, full 4K, FP16, on one T4, after warm-up, with GPU synchronisation, median of at least 100 runs. Include the base, scoring, padding, gather, refiner and write-back. Report peak memory and chunk size.

## Testing Decisions

A good test checks behaviour that matters to a result, through the pipeline interface, and not how a module is written inside. **The main test seam is the pipeline:** image, selection rule and budget in; restored image and selected tiles out. Use small synthetic images and fixed seeds. There is no earlier code to copy tests from.

- Parameter counts and output shapes match this spec.
- With fresh weights, the output equals the input.
- K = 0 returns the clipped base output. K = 510 equals refining every tile.
- The refiner receives exactly K crops.
- For random selected sets, `SSE(base) − SSE(output)` equals the sum of their gains, within float tolerance.
- Base output computed on a crop equals the same region of the full-image base.
- Tile index 124 maps to row 4, column 4, with its core starting at pixel (512, 512).
- The last row ignores padded pixels.
- A resumed run matches an uninterrupted one within tolerance.

## Out of Scope

- All-in-one restoration and degradation-specific expert routing.
- Deblurring, video and other tasks.
- Attention or state-space layers across tiles.
- Training the scorer jointly with the refiner.
- Quantisation, export and mobile deployment.
- Competing with large 4K models on absolute quality.

## Further Notes

### Choices made while writing this spec

These were not discussed in the design interview. Change any that are wrong.

- The stop gates apply to the paper refiner. The probe only checks the pipeline.
- The UHD-LL split sizes.
- The four statistics in `coarse_stats`, and the definition of gradient energy.
- Zero-initialised output heads.
- Step counts, learning rate, loss weights and batch size.
- Horizontal flips only.
- How the latency-matched and APE-style baselines are built.

### Weak points to watch

- 8× pooling may erase thin rain streaks before the scorer sees them.
- The base can only apply a smooth colour and brightness change, so it may help little with rain.
- With the probe, gathering crops may cost more time than it saves.
- Halo overlap makes refining all tiles costlier than one full-frame pass of the same refiner: about 1.27× for the probe and 1.56× for the paper model. Report savings against both where possible.
