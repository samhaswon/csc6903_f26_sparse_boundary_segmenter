# SwinV2 latent factorization accuracy screen

LittleBit approximates a dense projection using two binary factors with learned
row, column and latent scales and a parallel residual path. It initializes both
paths via SVD, then runs quantization-aware training with a full-precision
teacher and intermediate representation matching. Its accuracy results are
for language models. [LittleBit paper](https://arxiv.org/html/2506.13771)

This screen uses the canonical DIS checkpoint at 1024×1024 and K=192. It swaps
the two linear projections in each selected SwinV2 MLP for two sequential
linear layers with a rank bottleneck. GELU, attention, normalization, decoder
and refiner use the checkpoint weights. The final layer in each pair retains
the original bias. The dense MLP weights are 4C×C or C×4C, so the factor pair
costs 5Cr MACs per token and begins saving arithmetic below r=0.8C. The four
stages contain 17.25M MLP weights and about 115.96 GFLOPs of MLP projections at
this geometry. Most parameters are in the last two stages, which also account
for two thirds of the MLP arithmetic.

The binary-initialization case holds total rank equal to the 62.5% FP32 case.
It uses 75% of the rank for a primary path and the rest for an SVD of the
primary approximation error, with rank-one magnitude scales for both sign
factors. It evaluates the effective factors using FP32 linear layers. This
screens LittleBit-style initialization quality before QAT and does not
measure packed-weight storage or binary kernel speed. The primary and residual
factor pairs are concatenated for arithmetic equivalence in FP32.

## Results

| Variant | Mean IoU@0.5 | Mask disagreement | Selected tile overlap | Saved GFLOPs |
|---|---:|---:|---:|---:|
| Dense baseline | 0.72075 | 0.00% | 100.00% | 0.00 |
| All MLPs, 75% rank | 0.71636 | 1.78% | 85.66% | 7.25 |
| All MLPs, 62.5% rank | 0.70873 | 2.47% | 81.23% | 25.37 |
| All MLPs, 50% rank | 0.53159 | 4.75% | 68.75% | 43.49 |
| Last two stages, 62.5% rank | 0.71755 | 1.73% | 84.81% | 16.91 |
| All MLPs, binary initialization, 62.5% total rank | 0.15056 | 17.29% | 33.38% | 25.37 |

The late-stage FP32 case is the strongest accuracy-first candidate from this
screen. It removes 3.61M MLP weights and saves 16.91 GFLOPs. Its paired mean
IoU change is −0.32 percentage points, with a paired image-bootstrap 95%
interval of [−3.30, +2.35] points (20,000 resamples, seed 192). Two images
lost more than five points and the worst lost 25.99 points. Probability MAE
rose from 0.04637 to 0.05369. The mean and sample size do not establish
accuracy equivalence. [Per-image measurements](results.json)

The next accuracy test would fine-tune the late-stage FP32 factors first,
matching the teacher's late features, coarse logits and router scores while
retaining the supervised segmentation objective. Evaluate with free routing
on all of DIS-TE1 and inspect the per-image loss tail and boundary metrics.
The large binary initialization loss makes quantization-aware training with
a teacher a separate experiment. Attention projections were outside this
screen, including SwinV2's cosine Q/K path. Wall-clock gains depend on how
well the provider executes the two smaller matrix multiplications.

## Reproduction

```bash
.venv/bin/python -u -m analysis.swinv2_latent_factorization.evaluate \
    checkpoints/baseline_dis/best.pt "$DIS_ROOT/DIS-TE1" \
    analysis/swinv2_latent_factorization/results.json
```

The runner evaluates 24 seeded random DIS-TE1 images, paired across cases,
with the standard image preprocessing, 0.5 segmentation threshold and
explicit K=192 routing. It records IoU against ground truth, probability MAE
against the thresholded ground truth, binary disagreement with the teacher,
and selected-tile overlap. The static savings count MLP multiply-accumulates
as two FLOPs. No latency or whole-test-set accuracy is estimated from this
small screen. GPU inference requires access outside the sandbox.
