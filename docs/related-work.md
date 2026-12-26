# Related work: closest prior work (MAH-3)

Checked 26 December 2026 against the table in `docs/spec.md`.

## Contradictions with the spec's table
| Row | Verdict |
|---|---|
| APE | Holds. |
| UDR-Mixer | Holds. Its paper also says train and test share no scenes; `docs/leakage_report.md` contradicts that (800 train-test pairs at threshold 0.95). |
| ERR, R²UHD | Holds in substance. The arXiv number given (2612.12809) is R²UHD's only; ERR is 2503.13165. R²UHD refines the whole image, not selected regions. |
| C²SSM, CoDe-SSM, HiGLR | **Overstated for C²SSM.** It clusters all pixels softly to share context; it selects nothing. CoDe-SSM routes tokens between experts and HiGLR routes attention to key blocks, but neither skips any region. The clearer difference is that GainTile skips refinement, not only that its selection is trained on gain. C²SSM's arXiv number is 2602.21917. |

## Findings to act on
- **The APE baseline in the spec cannot reach the low budgets.** With its first exit after block 4, a tile costs at least 475.6M of the full 1,603.6M multiply-adds (29.7%, convolutions only, computed from the measured counts). The 10% and 25% budgets are below that floor. Either add a zero-block exit (base output) and record it as a departure, or compare at 50% and above.
- **C²SSM's 35.13 dB is not the highest reported figure.** R²UHD reports 35.24 dB with 0.34M parameters; UHDRes (34.93) and IERR (34.89) are also strong. Consider adding these to the spec.

## C²SSM colour space
`comput_psnr_ssim.py` from the C²SSM repository **defaults to the Y channel** (BT.601), so 35.13 dB is most likely Y-channel, not RGB. Not fully confirmed: `inference.py`, which may override the defaults, was not read, and the paper does not say which script it used.

It also differs from our `psnr_y`:
- it crops 1 border pixel by default; the official 4K-Rain13K script and `psnr_y` crop 4;
- its Y conversion expects BGR input.

So compare GainTile with published numbers using `psnr_y`, and do not treat small gaps to C²SSM as meaningful.

## Published 4K-Rain13K numbers
As reported by the authors or by later papers. None was reproduced. UDR-Mixer's is under the official script (Y channel, 4 px crop); the colour space of the others is not confirmed.

| Method | PSNR (dB) | SSIM | Params | Source |
|---|---|---|---|---|
| R²UHD | 35.24 | 0.956 | 0.34M | R²UHD, Table 1 |
| C²SSM | 35.13 | 0.956 | 2.71M | C²SSM paper Table 3 and README |
| UHDRes | 34.93 | 0.955 | 0.40M | quoted in R²UHD |
| IERR | 34.89 | 0.955 | 0.50M | quoted in R²UHD |
| ERR | 34.48 | 0.952 | 1.13M | ERR, Table 3 |
| UDR-Mixer | 34.30 | 0.951 | 4.90M | UDR-Mixer, Table 2 |

## Notes

### APE (Wang et al., ECCV 2022, arXiv 2203.11589)
**What it does.** Super-resolution on overlapping patches. A multi-exit network lets each patch leave early when a small regressor predicts little further gain.

**Method, in enough detail to adapt**
- Exits: the shared tail `T` is applied to intermediate body features, `y_i = T(f_i)`.
- Signal (incremental capacity): `I_i = tanh(P_i - P_(i-1))`, where `P` is PSNR against ground truth.
- Regressor: global average pooling of `f_i`, one linear layer, tanh. One regressor is shared by all exits.
- Loss: `sum_i |y_i - y|_1 + lambda * sum_i (I_hat_i - I_i)^2`, with `lambda = 1`.
- Training: initialise the multi-exit network from the pretrained model and train it on the summed L1 loss; compute target increments from it; then train network and regressor jointly.
- Inference: exit at exit `i` once `I_hat_i` is below a threshold. Raising the threshold saves computation. Threshold 0 is used for the quality comparison.
- Patches: 48 px, stride 46 (low-resolution), merged by weighting overlaps.
- Reported: on EDSR, exits every 4 layers worked best of 4, 2 and 1. Metrics are RGB PSNR/SSIM.

**Adaptation for MAH-19**

| APE | GainTile baseline |
|---|---|
| Super-resolution | Deraining refinement on a frozen base |
| Exits along a long body | After blocks 4, 8 and 16 |
| `P_0` for the first exit | PSNR of the base output (our choice) |
| Shared tail | Spec says output heads; decide shared or separate. Shared is closer to APE |
| Overlapping 48 px patches | 128 px tiles with halo 16 and taper |
| Regressor at each exit | Needed only at blocks 4 and 8 |

Tune the threshold on validation data to hit each average multiply-add target, counting the regressor. PSNR over valid pixels only. APE's official code (github.com/littlepure2333/APE) was not read.

**How GainTile differs.** GainTile decides before refining, from base features, and can skip a tile entirely under an exact budget. APE decides during refinement, its cost depends on a threshold, and every patch runs at least to the first exit.

### UDR-Mixer (Chen et al., arXiv 2405.17074; later IEEE TMM 2026)
**What it does.** Introduces 4K-Rain13K (12,500 training and 500 test pairs, synthetic, 3840x2160). Its model is an all-MLP network with a downsampled spatial branch and a full-resolution frequency branch, trained with L1. 200.1G FLOPs at 1024x1024.

**Protocol caveat.** In the arXiv version, JORDER-E, RCDNet, SPDNet, Restormer and DRSformer could not run full frames, so their inputs were resized down and the outputs resized back. Their scores are not full-resolution scores.

**How GainTile differs.** It processes every pixel with the same network; GainTile spends extra computation only on chosen tiles.

### ERR (Zhao et al., CVPR 2025, arXiv 2503.13165v1 read)
**What it does.** Three stages of increasing frequency and resolution: global mapping at 1/8, content at 1/4 with Mamba blocks, detail at full resolution with a frequency-windowed KAN. 1.13M parameters.

**Protocol caveat.** Says methods that cannot run full frames were split into pieces, yet several 4K-Rain13K baseline scores match UDR-Mixer's resized ones. Treat those rows with care.

**How GainTile differs.** ERR's full-resolution refinement covers the whole image; GainTile's covers K tiles chosen by predicted gain. The journal extension (IERR, arXiv 2604.15654) was not read.

### C²SSM (Wu et al., CVPR 2026, arXiv 2602.21917)
**What it does.** Groups pixels into a few cluster centres, runs a state space model over the centres and spreads the result back, with a parallel spatial-channel module for detail. 2.71M parameters; trained on 768 px crops with L1 and FFT losses in RGB.

**Numbers.** 35.13 dB / 0.956 on 4K-Rain13K, confirmed in both paper and README. Colour space unverified.

**How GainTile differs.** C²SSM saves computation by compressing global context; every pixel is still restored. GainTile selects which regions get more refinement.

### R²UHD (Su et al., preprint of 8 December 2026, arXiv 2612.12809)
**What it does.** A 1/8-resolution context stream and a 1/4-resolution detail stream refine each other over three stages, with self-attention on cluster centres. 0.34M parameters, 26.78G FLOPs at 1024x1024.

**Numbers.** 35.24 dB / 0.956 on 4K-Rain13K. Colour space not stated in the evaluation section.

**How GainTile differs.** Its computation is uniform across the image, with no tile selection. It is a serious quality and efficiency reference. It is very new and may change.

### CoDe-SSM (Su et al., arXiv 2607.29595)
**What it does.** Splits features into cluster-level context (state space model) and the clustering residual, which goes through a high-frequency mask and a top-2 mixture of convolution experts. 2.88M parameters.

**Scope.** Evaluated on UHD-LOL4K, Haze, Blur, Snow and UHD-Rain, not 4K-Rain13K.

**How GainTile differs.** It routes per token between experts for every token. GainTile decides per tile whether to refine at all. Any claim to be first at spatially selective computation in UHD restoration should be worded around this.

### HiGLR (Lee et al., arXiv 2611.33636)
**What it does.** All-in-one restoration. Block-routed sparse attention at middle scales, a fixed kernel at full resolution and a memory-efficient feed-forward network. 7M parameters.

**Scope.** Evaluated on AIO-3, AIO-5 and CDD-11, not on a UHD deraining benchmark.

**How GainTile differs.** HiGLR routes attention inside one network so each query block reads selected key blocks; all blocks are still processed. GainTile selects which tiles are refined.
