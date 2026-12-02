# Project log: sparse coarse-to-fine binary segmentation model

This is a ChatGPT summary of what has happened, what has been tried, and how that went.
For agents, this is an append only log that should be later edited (for clarity and results)
by a human. This is primarily for me to keep track of everything I've done and results. 
Don't read too much into this or of this, as it is rather verbose. The start of this is a 
post-hoc summary from ChatGPT when I had the idea to make this document, basically having it
take what I've done and summarize my thoughts. From there, it has been primarily updated by 
agents.

## Original concept

The project began with the goal of building a binary image-segmentation model with roughly BiRefNet-like boundary accuracy at a base resolution of 1024×1024, but with a substantially cheaper and more GPU-friendly decoder.

The main constraints and observations were:

* Training hardware: RTX 3060, 12 GB VRAM.
* Target base resolution: 1024×1024.
* Compute budget: approximately 450 GFLOPs, measured using PyTorch's built-in FLOP counter.
* Training should use BF16 AMP, TF32, activation checkpointing where useful, and other ordinary PyTorch optimizations.
* BiRefNet's decoder is powerful, particularly due to its high-resolution refinement and deformable operations, but deformable convolutions are disproportionately slow in wall-clock execution despite reasonable nominal FLOPs.
* Most pixels in these binary segmentation tasks are easy foreground or background pixels. Expensive dense refinement over the whole image is therefore wasteful.
* Long-range context matters. CNN-only architectures such as U²-Net can make locally reasonable but globally incorrect decisions, whereas Transformer-style attention can disambiguate distant regions.
* The intended architecture should therefore:

  * use attention for global semantic reasoning,
  * perform cheap dense prediction first,
  * explicitly supervise multiple resolutions,
  * spend expensive refinement capacity only on uncertain/hard areas,
  * preserve high-resolution local evidence through skip/detail features,
  * avoid deformable convolution.

A future extension was also discussed in which the final refinement head could operate at arbitrary source resolutions while the main network continued to work at a fixed canonical resolution. That idea was intentionally deferred. The current project remains focused on the base network resolution.

---

# Initial architecture

The first implementation used a hierarchical attention encoder and a coarse-to-fine decoder.

The broad structure was:

```text
1024×1024 RGB
      │
      ├── native-resolution detail stem
      │
      ▼
hierarchical attention encoder
      │
      ├── 256×256
      ├── 128×128
      ├──  64×64
      └──  32×32
              │
              ▼
       global attention
         at bottleneck
              │
              ▼
       supervised decoder
              │
      32 / 64 / 128 / 256
          side outputs
              │
              ▼
       dense coarse mask
              │
      learned sparse router
              │
              ▼
 selected 32×32 native tiles
              │
              ▼
 expensive local refiner
              │
              ▼
       final 1024² mask
```

The initial philosophy was essentially a structured MoE:

* 32×32 expert: global semantics/topology.
* 64×64 expert: coarse correction.
* 128×128 expert: shape/localization.
* 256×256 expert: high-resolution dense prediction.
* 1024×1024 sparse expert: exact boundary/detail correction.

Unlike a generic MoE, expert specialization was forced by resolution, supervision, and topology 
instead of being left for the router to discover.

The final sparse stage operates on regular tiles rather than individual sparse pixels. Tile 
extraction/refinement/scattering was implemented using ordinary GPU-friendly operations such as 
`unfold`, `topk`, batched dense convolution/attention, and `fold`.

This was intentional. Regular kernels were preferred over theoretically cheaper but poorly optimized 
sparse/deformable operators.

# Initial implementation details

The first model configuration was approximately:

```text
encoder widths:  96, 192, 384, 512
encoder depths:   2,   2,   8,   3
attention heads:  3,   6,  12,  16
decoder width:   112
refiner width:    96
refiner blocks:    6
```

The encoder used:

* local/window attention at higher resolutions,
* full global attention at the 32×32 bottleneck.

The decoder initially used:

* FPN-like feature propagation,
* deep supervision,
* lightweight separable residual blocks,
* a sparse final refinement head.

The first measured compute figure was:

```text
353.13 GFLOPs
```

with the heavy refinement path capped at 12.5% of 32×32 output tiles.

Dataset layout was established as:

```text
./images/
./masks/

./eval_images/
./eval_masks/
```

with image/mask pairs sharing identical filenames.

# First major failure: decoder propagated mistakes

The first rough training run produced:

```text
mIoU:     0.78523642
mIoU@0.5: 0.79052884
MAE:      9.13676366
```

Qualitatively:

* 32×32 got the rough idea.
* 64×64 sharpened the shape but propagated errors.
* 128×128 repeated and sometimes enlarged those errors.
* 256×256 became visibly underpowered and leaked image texture into the mask.
* The final sparse refiner behaved correctly given the errors it received.

This was an important result: the sparse final refiner was not the main failure.

The dense hierarchy was.

# Decoder redesign: residual logit correction cascade

The original FPN-like behavior was replaced with explicit residual prediction.

Instead of independent predictions:

```text
F32  -> P32
F64  -> P64
F128 -> P128
F256 -> P256
```

the decoder became:

```text
P32 = head32(F32)

P64  = upsample(P32)  + Δ64
P128 = upsample(P64)  + Δ128
P256 = upsample(P128) + Δ256
```

Other changes included:

* learned concatenative lateral fusion instead of simple feature addition,
* stronger 128/256 refinement blocks,
* removal of overly conservative `1e-3` residual scaling in decoder blocks,
* semantic gating of lateral features,
* explicit weighting of errors from the previous stage,
* soft occupancy targets at coarse resolutions,
* hard targets at higher resolutions.

The intended behavior became:

```text
32: solve semantics/topology
64: repair 32
128: repair 64
256: repair 128 and localize boundaries
1024 sparse head: exact edge cleanup
```

This produced a major improvement:

```text
mIoU:     0.86044093
mIoU@0.5: 0.86892344
MAE:      4.28652749
```

This was roughly U²-NetP + chunked-inference territory qualitatively and quantitatively.

# Final BCE + IoU + SSIM loss

A BiRefNet-inspired final loss was tested:

```text
L_final =
    1.0  * BCE
  + 0.5  * soft IoU
  + 0.25 * SSIM
```

Result:

```text
mIoU:     0.85916377
mIoU@0.5: 0.86724493
MAE:      4.02890151
```

Outcome:

* mIoU was essentially flat/slightly worse.
* MAE improved.
* Difficult qualitative cases improved.
* Easy cases sometimes got worse.
* Errors sometimes became larger/coherent through the cascade.

Conclusion:

The global structural loss was not the main missing piece.

It was kept because it improved some local/structural behavior, but it did not solve the 
architecture's primary weakness.

# Localized refinement loss

A refinement-focused loss was added around:

* ground-truth boundaries,
* coarse-prediction errors,
* router-selected tiles.

The localized term used BCE + SSIM rather than another local IoU term.

Relevant settings became roughly:

```python
ROUTER_LOSS_WEIGHT = 0.25
SIDE_LOSS_WEIGHTS = (0.10, 0.15, 0.20, 0.30)
SOFT_SIDE_TARGETS = (True, True, False, False)
SIDE_ERROR_WEIGHT = 3.0

FINAL_BCE_WEIGHT = 1.0
FINAL_IOU_WEIGHT = 0.5
FINAL_SSIM_WEIGHT = 0.25

REFINEMENT_LOSS_WEIGHT = 0.5
REFINEMENT_BCE_WEIGHT = 1.0
REFINEMENT_SSIM_WEIGHT = 0.5
```

Result:

```text
mIoU:     0.86173478
mIoU@0.5: 0.87066668
MAE:      4.50404569
```

This slightly improved overlap but worsened MAE.

The router appeared to be working adequately, though efficiency was left for later investigation.

# ReLU experiment

The original implementation contained many GELUs.

Based on prior experiments showing that GELU hurt U²-Net-style segmentation performance, ReLU was 
tested specifically in:

* 128×128 decoder,
* 256×256 decoder,
* sparse final refiner.

The Transformer encoder retained GELU.

Result:

```text
mIoU:     0.86685696
mIoU@0.5: 0.87551587
MAE:      3.86051674
HCE:      224.4
```

This was a clean improvement.

Conclusion:

ReLU was retained.

The HCE result also suggested that the final boundary behavior was much better than the 
overall mIoU implied.

# Decoder capacity experiment: failed

At this point the model measured:

```text
Parameters: 28,668,366
FLOPs:      393.31 GFLOPs
```

Two blocks were added at 128×128 and one at 256×256.

New model:

```text
Parameters: 31,334,094
FLOPs:      438.81 GFLOPs
```

Result:

```text
mIoU:     0.86028977
mIoU@0.5: 0.86835873
MAE:      4.41533913
```

This was worse.

Qualitatively, deeper stages appeared to lose semantic intent and revert toward 
appearance/color-based shortcuts.

Conclusion:

More high-resolution decoder depth was actively harmful.

The hypothesis became that repeated high-resolution processing was diluting semantic information 
with appearance-rich lateral features.

# Reducing 256-stage depth: strong success

As a quick reversal experiment, two 256-stage blocks were removed.

New model:

```text
Parameters: 21,567,438
FLOPs:      333.72 GFLOPs
```

Result:

```text
mIoU:     0.87845888
mIoU@0.5: 0.88838258
MAE:      3.68000108
```

This was substantially better despite using far less compute.

The errors also became more understandable.

Conclusion:

The model did not need more high-resolution depth.

The remaining issue appeared to be propagation of bad early semantic hypotheses.

# Learned semantic inheritance gates

To allow later stages to reject bad inherited logits, the cascade was changed from:

```text
P128 = upsample(P64) + Δ128
```

to:

```text
P128 = g128 * upsample(P64) + Δ128
```

with analogous gates at 64 and 256.

Each gate:

* is spatial,
* has one channel,
* is produced by a lightweight 1×1 convolution,
* uses sigmoid,
* is initialized near pass-through (`bias = 2`, approximately 0.88).

The delta branch remained ungated.

Results:

### Epoch 72

```text
mIoU:     0.88066283
mIoU@0.5: 0.88998087
MAE:      3.56679422
```

### Epoch 85

```text
mIoU:     0.87943210
mIoU@0.5: 0.88886025
MAE:      3.74217547
```

Stage metrics at epoch 85:

```text
IoU32:    0.8107
IoU64:    0.8590
IoU128:   0.8774
IoU256:   0.9025
IoUfinal: 0.9039
```

Gate means:

```text
64:  0.7802
128: 0.6071
256: 0.5592
```

The gates were clearly active rather than collapsing to one.

Conclusion:

The gating hypothesis was correct.

Later stages genuinely benefited from being able to distrust inherited predictions.

# Strengthening the 32×32 semantic bottleneck

The 32-stage depth was increased from 2 to 4.

The goal was to improve long-range/global semantic reasoning cheaply, since 32×32 attention 
operates on only 1024 tokens.

### Epoch 74

```text
mIoU:     0.87486712
mIoU@0.5: 0.88484068
MAE:      3.90161182
```

### Epoch 98

```text
mIoU:     0.87383843
mIoU@0.5: 0.88362380
MAE:      3.83658634
HCE:      204.3
```

Stage metrics at epoch 98:

```text
IoU32:    0.8247
IoU64:    0.8764
IoU128:   0.8946
IoU256:   0.9198
IoUfinal: 0.9206
```

This helped the 32-stage somewhat, but not dramatically.

Conclusion:

Capacity was part of the problem, but not the dominant one.

The nature of the remaining errors increasingly looked like a training/generalization issue.

# Increasing early-stage supervision

The side weights originally were:

```python
SIDE_LOSS_WEIGHTS = (0.10, 0.15, 0.20, 0.30)
```

This made the first and most semantically important stage the least supervised.

A more aggressive experiment used:

```python
SIDE_LOSS_WEIGHTS = (0.30, 0.25, 0.20, 0.30)
```

Result at epoch 88:

```text
mIoU:     0.88682095
mIoU@0.5: 0.89765570
MAE:      3.12245428
HCE:      207.6
```

Stage metrics:

```text
IoU32:    0.8294
IoU64:    0.8778
IoU128:   0.8934
IoU256:   0.9140
IoUfinal: 0.9152
```

Qualitatively, the errors became noticeably better.

Conclusion:

The early semantic stages were indeed under-supervised.

This also strengthened the hypothesis that the model was undertrained rather than 
fundamentally underpowered.

# Full augmentation run: major breakthrough

A full augmentation suite was then added.

No architecture changes were made.

Very early in the run, at epoch 7:

```text
mIoU:     0.90898310
mIoU@0.5: 0.92099876
MAE:      2.06059205
```

Stage metrics:

```text
IoU32:    0.8589
IoU64:    0.9023
IoU128:   0.9148
IoU256:   0.9359
IoUfinal: 0.9388
```

This was the clearest evidence that the earlier strange color/appearance shortcuts were primarily 
caused by insufficient data variation.

The augmentation suite dramatically improved the 32-stage semantic representation without changing 
architecture.

# Mature result on the original dataset

By epoch 38:

```text
mIoU:     0.93189970
mIoU@0.5: 0.94456938
MAE:      1.86769240
HCE:      149.6
```

Stage metrics:

```text
IoU32:    0.8983
IoU64:    0.9380
IoU128:   0.9465
IoU256:   0.9627
IoUfinal: 0.9634
```

Recovery:

```text
32 -> 64:    0.5238
64 -> 128:   0.4184
128 -> 256:  0.4618
256 -> final: 0.0437
```

Gate means:

```text
64:  0.7942
128: 0.8955
256: 0.6853
```

This stage behavior was considered healthy:

* 32 had become a strong semantic anchor.
* 64 still performed meaningful semantic correction.
* 128 mostly trusted the inherited result.
* 256 became selectively corrective again because of its higher spatial precision.
* The final sparse refiner made only a small IoU difference but appeared to contribute disproportionately to HCE/boundary quality.

The architecture was considered validated on this dataset.

# Reference results on that dataset

The older comparison table was:

| Model / Method           |       mIoU |   mIoU@0.5 |         MAE |   HCE |
| ------------------------ | ---------: | ---------: | ----------: | ----: |
| BiRefNet                 | 0.95078197 | 0.96431441 |  1.13846406 | 218.1 |
| U²-Net                   | 0.91900272 | 0.93312760 |  1.77361109 | 276.1 |
| U²-NetP                  | 0.81913939 | 0.83019210 |  7.66510450 | 310.3 |
| StraightU²-Net           | 0.81821826 | 0.83248770 |  6.23616959 | 356.6 |
| DeepLabV3-MobileNetV3    | 0.65540375 | 0.66071213 | 14.67025902 | 220.9 |
| MediaPipe                | 0.55579589 | 0.55700667 | 35.15274714 | 482.6 |
| Current model, augmented | 0.93189970 | 0.94456938 |  1.86769240 | 149.6 |

Caveat: the test set changed slightly over time, so direct comparison of HCE and other numbers 
against older entries should not be treated as perfectly controlled.

Also, the external `mIoU` calculation differs from the training code's `eval_iou`, although each is 
internally consistent across runs.

# Transfer to DIS5K

After getting satisfactory results on the original dataset, training moved to DIS5K from the 
Dichotomous Image Segmentation work.

The first DIS5K experiment intentionally used no augmentations.

At epoch 71:

```text
mIoU:     0.44449250
mIoU@0.5: 0.45336902
MAE:      29.77380280
HCE:      197.0
```

Training/evaluation statistics:

```text
IoU32:    0.3668
IoU64:    0.4214
IoU128:   0.4558
IoU256:   0.5283
IoUfinal: 0.5301
```

Gate means:

```text
train:
64:  0.6259
128: 0.4311
256: 0.4633

eval:
64:  0.5894
128: 0.3908
256: 0.4178
```

The later stages were heavily discounting inherited predictions, especially at 128 and 256.

Interpretation:

* The cascade itself is still functioning.
* Every stage improves the previous one.
* The initial semantic hypothesis is very weak.
* The final refiner is not the primary problem.
* DIS5K's small and heterogeneous training set is likely causing a strong generalization problem.
* Epoch-to-epoch variation also suggests data/training limitations rather than a simple fixed capacity ceiling.

DIS5K contains only about 3,000 training images while covering a large and difficult range of 
objects and failure modes, making training from scratch without augmentation particularly harsh.

The current expectation is that augmentation will again be important before changing architecture.

# What worked

The strongest successful changes were:

1. Explicit residual logit cascade instead of independent/FPN-like side outputs.
2. Deep supervision at 32, 64, 128, and 256.
3. Previous-stage error-weighted side supervision.
4. Learned semantic inheritance gates.
5. ReLU in the later dense decoder and sparse refiner.
6. Reducing excessive 256-stage depth.
7. Stronger early-stage loss weighting.
8. Full augmentation, by far one of the largest improvements.
9. Full global attention at the 32×32 bottleneck.
10. Sparse tile-based final refinement using regular GPU-friendly kernels.
11. Avoiding deformable convolution.

# What failed or underperformed

Several plausible ideas were tested and either failed or gave little benefit:

### More 128/256 decoder depth

This significantly increased compute:

```text
393.31 -> 438.81 GFLOPs
```

but reduced accuracy.

The later decoder appeared to drift toward local color/texture shortcuts.

### Global BCE + IoU + SSIM as the main fix

It improved MAE and some difficult qualitative cases but did not materially improve mIoU.

### Localized refinement loss

It gave a small mIoU improvement but worsened MAE in its first isolated experiment.

It remained useful as part of the eventual training setup but was not itself transformative.

### Additional 32-stage depth

Increasing the bottleneck from 2 to 4 blocks helped somewhat but much less than proper augmentation.

### Generic MoE concept

An earlier unrelated full-MoE attempt increased model size without increasing accuracy.

This helped motivate the current structured-expert design, where specialization is imposed by 
resolution and supervision.

# Important architectural lessons

## More compute was often worse

The model improved substantially when the 256-stage decoder was made shallower:

```text
438.81 GFLOPs -> 333.72 GFLOPs
```

while accuracy increased.

The project repeatedly demonstrated that FLOP count and useful representational capacity were not 
interchangeable.

## Semantic preservation matters more than brute-force high-resolution refinement

Most serious errors began early in the cascade.

Once a wrong semantic hypothesis was established, higher-resolution layers could sharpen the wrong 
answer.

The semantic gates helped because later stages gained the ability to reject inherited logits.

## High-resolution appearance features are dangerous

Repeated injection of high-resolution lateral features encouraged color/texture shortcuts.

Learned fusion, gating, ReLU, stronger early semantics, and augmentation all helped control this.

## Augmentation mattered more than expected

Before augmentation, the model looked underpowered and occasionally bizarre.

After augmentation, the same architecture quickly reached approximately U²-Net or better overlap 
metrics.

This was probably the single strongest evidence that many earlier "capacity" failures were actually 
shortcut-learning/generalization failures.

## The sparse final refiner appears successful

Throughout the project, the final refinement stage generally behaved correctly when given a 
reasonable coarse mask.

Its contribution to raw IoU is often small, but HCE and visual edge quality suggest that its 
corrections are concentrated on geometrically important pixels.

That is consistent with the project's original design goal.

# Current architecture philosophy

The project has converged toward:

```text
                    1024×1024 RGB
                         │
             ┌───────────┴───────────┐
             │                       │
       shallow detail path     attention encoder
                                     │
                        local attention at high res
                                     │
                        global attention at 32²
                                     │
                                     ▼
                                 P32
                                     │
                           learned semantic gate
                                     │
                              + correction Δ64
                                     ▼
                                 P64
                                     │
                           learned semantic gate
                                     │
                             + correction Δ128
                                     ▼
                                P128
                                     │
                           learned semantic gate
                                     │
                             + correction Δ256
                                     ▼
                                P256
                                     │
                           sparse tile router
                                     │
                native detail + semantic context
                                     │
                             heavy local refiner
                                     │
                                     ▼
                              final 1024² mask
```

The intended division of labor is now fairly clear:

```text
32:
global semantic interpretation

64:
major semantic/shape correction

128:
refinement with relatively high trust in inherited semantics

256:
high-resolution correction/localization

1024 sparse stage:
precise difficult-edge correction
```

# Current status

On the original dataset, the architecture appears successful enough to consider the base design 
validated.

Best mature result discussed:

```text
mIoU:     0.93189970
mIoU@0.5: 0.94456938
MAE:      1.86769240
HCE:      149.6
```

The current challenge is DIS5K generalization.

The first unaugmented DIS5K run is poor:

```text
mIoU:     0.44449250
mIoU@0.5: 0.45336902
MAE:      29.77380280
HCE:      197.0
```

but the stage progression remains sensible, suggesting that the architecture has not obviously broken.

The immediate hypothesis is that DIS5K requires substantially stronger augmentation/generalization 
pressure before additional model capacity should be considered.

# Likely next steps

1. Train on DIS5K with the full augmentation suite before making architectural changes.
2. Watch `IoU32` closely. If augmentation substantially raises it, the bottleneck is primarily generalization/training rather than capacity.
3. If `IoU32` remains poor after proper augmentation, revisit the 32×32 semantic representation:

   * potentially width,
   * potentially pretrained initialization,
   * potentially stronger global/context processing.
4. Avoid adding more 128/256 depth unless diagnostics clearly justify it.
5. Leave the sparse final refiner largely alone until the dense hierarchy is producing consistently correct semantics.
6. Later, once accuracy stabilizes, revisit routing efficiency and determine whether the expensive refinement budget can be reduced without harming HCE.
7. The arbitrary-resolution/native-resolution refinement extension remains a future project, not part of the current base-resolution design.

# Evaluation metric integration

Updated `evaluate.py` to compute the existing `metrics.py` implementations of S-measure,
F-measure, E-measure, and normalized MAE during inference. The evaluation summary now reports
S-measure and MAE, plus adaptive, mean-threshold, and maximum-threshold values for F-measure and
E-measure.

## SwinV2-T pretrained encoder integration

Replaced the scratch hierarchical encoder with `torchvision.models.swin_v2_t`, retaining the
existing decoder, semantic gates, side supervision, router, context path, and sparse refiner. The
encoder now emits native 96/192/384/768-channel features at 1/4, 1/8, 1/16, and 1/32 resolution.

The local upstream-format checkpoint in `pretrained_weights/` is auto-discovered and converted to
torchvision key names. The conversion reshapes the upstream 64x64 relative-position indices to
torchvision's equivalent flat representation, allowing strict loading of all 233 tensors with zero
missing or unexpected keys. Training and evaluation now use ImageNet normalization.
Training uses separate 2e-4 decoder and 2e-5 encoder optimizer groups, freezes the full encoder
initially, enables stage 4 at epoch 5, and enables stages 3-4 at epoch 15. Resume loading restores
the full model and optimizer without reapplying pretrained weights.

Validation completed on CPU because the local NVIDIA driver was unavailable. A 1024-square forward
pass produced feature maps at 256, 128, 64, and 32 square, with all decoder outputs preserving their
expected shapes. Frozen encoder parameters received no gradients, while all 32 trainable stage-4
parameter tensors received gradients after unfreezing. The existing tests pass. PyTorch's FLOP
counter reports 28,894,219 parameters and 358.78 GFLOPs, or 79.7% of the 450 GFLOP budget.

The training validation loop now displays a batch-level tqdm progress bar with the current
validation loss, matching the visibility already provided by the training loop.

A separate `train_ddp.py` entry point now supports one-process-per-GPU NCCL training. Running it
directly spawns across every visible GPU, while torchrun launch is also supported. Training data is
sharded with `DistributedSampler`; rank 0 uses GPU 0 for full-dataset evaluation and checkpointing
after both ranks finish each training epoch. Compilation and AMP default to off. The optimizer keeps
all encoder parameters from startup, and the DDP wrapper is rebuilt at staged-unfreeze boundaries so
newly trainable Swin stages receive synchronized gradient hooks without rebuilding optimizer state.
The DDP wrapper uses PyTorch's current `forward_sync_buffers=True` option, avoiding the deprecated
`broadcast_buffers` argument while retaining initialization and per-forward buffer synchronization.

No augmentations except flip augmentations:

Epoch 36 (TE1):
```
mIoU:     0.66858643
mIoU@0.5: 0.67338095
S-measure: 0.82001743
F-measure (adaptive/mean/max): 0.75608658 / 0.76648452 / 0.77438097
E-measure (adaptive/mean/max): 0.85939139 / 0.85904811 / 0.86262279
MAE:      0.06290004
HCE:      109.1
```

Epoch 36 (TE1-4, full):
```
mIoU:     0.73396654
mIoU@0.5: 0.73966747
S-measure: 0.85138346
F-measure (adaptive/mean/max): 0.82297983 / 0.82612591 / 0.83448430
E-measure (adaptive/mean/max): 0.90428800 / 0.90105141 / 0.90524456
MAE:      0.05352923
HCE:      350.9
```

Stats:
```
epoch=036 train_final_bce=0.0263 train_final_iou=0.0684 train_final_ssim=0.2247 train_localized_bce=0.1236 train_localized_ssim=0.2480 train_refinement_loss=0.2476 train_final_global_loss=0.1167 train_final_loss=0.2405 train_refinement_region_fraction=0.1794 train_ssim_region_fraction=0.2633 train_gate64_mean=0.6078 train_gate128_mean=0.7672 train_gate256_mean=0.7461
epoch=036 eval_loss=2.4790 eval_iou=0.7554 eval_dice=0.8607 eval_gate64_mean=0.6035 eval_gate128_mean=0.7343 eval_gate256_mean=0.7221
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5239, 0.3095, 0.2056)  128=(0.2891, 0.0542, 0.0005)  256=(0.3361, 0.0617, 0.0196)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5571, 0.3297, 0.1781)  128=(0.3905, 0.0866, 0.0005)  256=(0.4130, 0.0967, 0.0293)
IoU32: 0.6141  IoU64: 0.6832  IoU128: 0.7193  IoU256: 0.7527  IoUfinal: 0.7554
Recovery 32->64: 0.3529  64->128: 0.3141  128->256: 0.2460  256->final: 0.0327
```

## Execution-time benchmark

Added `benchmark.py` for synchronized per-image execution-time measurement. By default, it runs both
eager and `torch.compile` modes over all four DIS5K test subsets (DIS-TE1 through DIS-TE4). It can
instead use the skin evaluation split, with configurable dataset roots and skin slice bounds. The
summary reports warm-up time, total model time, mean/median/p95 latency, and throughput. Dataset
I/O, resize, normalization, and host-to-device transfer are excluded from model timings.

Results:
```
eager
  images:          2,000
  warm-up:         13.768 s
  model total:     1153.054 s
  mean latency:    576.527 ms/image
  median latency:  586.476 ms/image
  p95 latency:     589.559 ms/image
  throughput:      1.735 images/s
compiled
  images:          2,000
  warm-up:         47.875 s
  model total:     843.981 s
  mean latency:    421.990 ms/image
  median latency:  410.842 ms/image
  p95 latency:     436.804 ms/image
  throughput:      2.370 images/s

Compiled speedup: 1.366x
```

## Model configuration cleanup

Removed the unused `encoder_depths`, `encoder_heads`, `window_sizes`, and `checkpoint_encoder`
fields from `ModelConfig`. The first three described the superseded custom encoder, while
`checkpoint_encoder` had no implementation and did not change model behavior. Stale arguments in
the FLOP utility and semantic-gate test were removed as well.

## High-resolution detail-proposal routing

Added a routing-only detail-proposal branch operating on the same normalized image as the encoder.
A stride-2 convolution produces 16 channels at 512×512, followed by three depthwise-separable ReLU
residual blocks and a one-channel proposal head. Proposal probabilities are max-pooled into the
existing 32×32 refinement-tile grid and added to the established uncertainty/router score with the
configurable `detail_router_weight`. The sparse budget remains 128 of 1,024 tiles, and the branch
never modifies segmentation logits or refiner features directly.

Training now constructs a lost-detail target by area-downsampling ground truth to the dense
semantic resolution, bilinearly reconstructing it at native resolution, thresholding absolute
reconstruction error, dilating it, and max-pooling it to 512×512. A positive-weighted BCE term is
added without changing the existing losses. Training and validation report proposal loss, mean
probability, active-pixel fraction, precision, recall, and the fraction of selected tiles supported
by the detail proposal.

Checkpoint loading remains strict throughout training, evaluation, benchmarking, and ONNX export.

The expanded tests cover target behavior for uniform masks, thin lines, narrow appendages, small
holes, and large-object boundaries; proposal gradients; routing changes and the fixed tile cap;
encoder freezing; and strict checkpoint loading. A real CPU 1024×1024 inference
forward confirmed 512×512 detail logits, all existing output shapes, and 128 selected tiles. The
full test suite passed. PyTorch's FLOP counter reports 28,895,980 parameters and 359.64 GFLOPs:
189.49 encoder, 67.19 decoder, 0.86 detail-proposal, and 98.32 sparse-refiner GFLOPs. This uses 79.9%
of the 450 GFLOP budget.

## Ten-sample INT8 QAT experiment

Added `quantize_qat.py` as an intentionally small quantization experiment. It strictly loads
`checkpoints/best.pt`, inserts fake quantization around Conv2d and Linear weights and outputs,
freezes the encoder, and fine-tunes the remaining parameters on exactly ten DIS5K training samples.
It then removes the training wrappers, saves a normal current-format checkpoint, exports a
floating-point ONNX model, and creates a mixed-precision QDQ INT8 model with Conv, MatMul, and Gemm
quantization. Unsupported routing and Transformer operations remain floating point. The script
benchmarks both ONNX models on CPU and CUDA when available and evaluates the INT8 model on DIS-TE1.
The `--skip-accuracy` flag bypasses segmentation metrics while retaining fitting, export, and speed
tests. `onnxscript` was added because PyTorch's dynamo ONNX exporter is required by this model's
LayerNorm and sparse fold path.

The complete workflow was tested on CPU because no CUDA device was available. Ten-sample QAT took
about 159 seconds. The floating-point ONNX model was 125.0 MB and the INT8 model was 39.2 MB. With
two warm-ups and five measured runs, CPU latency was 2835.812 ms for float and 2909.974 ms for INT8,
so quantization was slightly slower at 0.975x on this CPU. CUDA timing could not be measured without
a working driver. A ten-image DIS-TE1 smoke evaluation of the quantized model produced:

```
mIoU:     0.37413266
mIoU@0.5: 0.37477955
S-measure: 0.57476243
F-measure (adaptive/mean/max): 0.50954200 / 0.50895384 / 0.51083964
E-measure (adaptive/mean/max): 0.67496578 / 0.67576692 / 0.67820160
MAE:      0.19675624
```

These numbers are only a smoke test. Ten training and ten evaluation samples are not enough to
support a quality conclusion, and the lack of CPU speedup shows that QDQ graph size reduction does
not guarantee faster execution for this mixed Transformer/sparse-routing architecture.

## Tile-level detail-proposal supervision

Replaced the 512x512 pixel-level proposal BCE with supervision on the sparse refiner's native tile
grid. The lost-detail mask is still constructed at full resolution from quarter-resolution semantic
degradation and retains the existing optional dilation, but each 32x32 native tile is now positive
when it contains at least `DETAIL_TILE_MIN_PIXELS` lost-detail pixels. The default is one pixel.

Raw 512x512 proposal logits are max-pooled into bins aligned with the routing grid before applying
`BCEWithLogitsLoss`, with `DETAIL_POS_WEIGHT` increased to 4.0. Routing continues to use the existing
max-pooled probability map and the tile budget is unchanged. Training and evaluation diagnostics
now report tile loss, recall, precision, target-positive fraction, and predicted-positive fraction.

Results:

Epoch 33 (TE1):
```
mIoU:     0.66202044
mIoU@0.5: 0.66650304
S-measure: 0.81592037
F-measure (adaptive/mean/max): 0.75190047 / 0.76209923 / 0.76999525
Weighted F-measure: 0.71918457
E-measure (adaptive/mean/max): 0.85929376 / 0.85736428 / 0.86071606
MAE:      0.06307418
HCE:      148.8
```

Epoch 33 (TE1-4):
```
mIoU:     0.73018336
mIoU@0.5: 0.73562193
S-measure: 0.84795877
F-measure (adaptive/mean/max): 0.81923767 / 0.82283256 / 0.83183189
E-measure (adaptive/mean/max): 0.90322935 / 0.89966053 / 0.90369807
MAE:      0.05420307
HCE:      1072.7
```

Stats:
```
epoch=033 train_final_bce=0.0295 train_final_iou=0.0741 train_final_ssim=0.2270 train_localized_bce=0.1374 train_localized_ssim=0.2544 train_refinement_loss=0.2646 train_final_global_loss=0.1233 train_final_loss=0.2556 train_refinement_region_fraction=0.1802 train_ssim_region_fraction=0.2642 train_gate64_mean=0.5949 train_gate128_mean=0.7331 train_gate256_mean=0.7297 train_detail_tile_loss=0.9000 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4789 train_detail_tile_recall=0.8366 train_detail_tile_precision=0.4445 train_detail_supported_tiles=0.6534
epoch=033 eval_loss=2.7060 eval_iou=0.7605 eval_dice=0.8640 eval_gate64_mean=0.6044 eval_gate128_mean=0.7208 eval_gate256_mean=0.7065 eval_detail_tile_loss=0.9389 eval_detail_tile_recall=0.8328 eval_detail_tile_precision=0.4611 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.4978 eval_detail_supported_tiles=0.7781
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5338, 0.3157, 0.2067)  128=(0.4271, 0.0509, 0.0005)  256=(0.4113, 0.0578, 0.0169)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5284, 0.3162, 0.1822)  128=(0.4333, 0.0879, 0.0011)  256=(0.4784, 0.1008, 0.0277)
IoU32: 0.6100  IoU64: 0.6810  IoU128: 0.7246  IoU256: 0.7578  IoUfinal: 0.7605
Recovery 32->64: 0.3672  64->128: 0.3269  128->256: 0.2523  256->final: 0.0322
```

## Reference-compatible HCE evaluation

Corrected `evaluate.py` to match the reference HCE calculation. Ground truth is thresholded before
skeletonization, `relax_HCE` now receives ground truth before prediction, and the four returned HCE
components are summed for each image. Evaluation reports the mean of those per-image totals rather
than the mean of all four components, which previously divided the reported HCE by four in addition
to swapping the false-positive and false-negative inputs.

## Opt-in ONNX export benchmark

Added a `--benchmark` mode to `export_onnx.py`. After export, it measures eager FP32 PyTorch on
CUDA when available (otherwise CPU), followed by ONNX Runtime with the CPU, CUDA, and TensorRT
execution providers. All backends receive the same input and use configurable warmup and measured
iteration counts. Timing excludes model/session setup and warmup. Missing or failing GPU providers
are reported and skipped without preventing the remaining benchmarks from running.

The benchmark now imports the pip-installed TensorRT package before creating ONNX Runtime
sessions. This preloads TensorRT's shared libraries from its private `site-packages/tensorrt_libs`
directory, allowing the ONNX Runtime TensorRT provider to resolve them without requiring a global
`LD_LIBRARY_PATH` modification. PyTorch is already imported first and similarly preloads the CUDA
13 libraries bundled in the environment.

Results of that:
```
Performance benchmark: 5 warmups, 20 measured iterations
Only synchronous model execution is timed; setup and warmup are excluded.
PyTorch FP32 (cuda)          mean   604.578 ms  median   604.775 ms     1.654 images/s
ONNX Runtime CPU             mean  3698.287 ms  median  3581.134 ms     0.270 images/s
ONNX Runtime CUDA            mean   510.273 ms  median   510.356 ms     1.960 images/s
ONNX Runtime TensorRT        mean   263.394 ms  median   263.306 ms     3.797 images/s
```

## Quota-based detail routing

Replaced additive semantic/detail tile ranking with independent quota routing. The configurable
`DETAIL_QUOTA_FRACTION` defaults to 0.25 and is clamped to `[0.0, 1.0]`. Detail and semantic quotas
are complementary rounded portions of the unchanged total refinement budget. Initial selections
are deduplicated, then overlap deficits are filled from the semantic ranking. The final tile IDs are
always unique and never exceed the total refinement quota.

Added routing diagnostics for the configured fraction, both quota sizes, unique initial selections,
overlap, semantic backfill, and final selection count. Training, DDP validation, standalone
evaluation, and FLOP reporting expose the new split. The existing detail loss, recall, precision,
and supported-tile diagnostics remain unchanged.

Results:

Epoch 24 (TE1):
```
mIoU:     0.65928205
mIoU@0.5: 0.66379223
S-measure: 0.81533372
F-measure (adaptive/mean/max): 0.75729603 / 0.76711507 / 0.77410766
Weighted F-measure: 0.72110006
E-measure (adaptive/mean/max): 0.86038213 / 0.85666210 / 0.86037528
MAE:      0.06193229
HCE:      159.9

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=9.0 semantic_backfill_tiles=9.0 final_selected_tiles=128.0
```

Stats:
```
epoch=024 train_final_bce=0.0367 train_final_iou=0.0904 train_final_ssim=0.2342 train_localized_bce=0.1686 train_localized_ssim=0.2694 train_refinement_loss=0.3033 train_final_global_loss=0.1404 train_final_loss=0.2921 train_refinement_region_fraction=0.1811 train_ssim_region_fraction=0.2738 train_gate64_mean=0.5491 train_gate128_mean=0.7219 train_gate256_mean=0.7540 train_detail_tile_loss=0.9156 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4904 train_detail_tile_recall=0.8352 train_detail_tile_precision=0.4363 train_detail_supported_tiles=0.7147 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.6 semantic_backfill_tiles=6.6 final_selected_tiles=128.0
epoch=024 eval_loss=2.5598 eval_iou=0.7506 eval_dice=0.8575 eval_gate64_mean=0.5313 eval_gate128_mean=0.6991 eval_gate256_mean=0.7271 eval_detail_tile_loss=0.9491 eval_detail_tile_recall=0.8419 eval_detail_tile_precision=0.4495 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.5171 eval_detail_supported_tiles=0.8439 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=8.1 semantic_backfill_tiles=8.1 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.6768, 0.3419, 0.2158)  128=(0.4859, 0.0497, 0.0002)  256=(0.3379, 0.0532, 0.0105)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7326, 0.3747, 0.2181)  128=(0.5509, 0.0849, 0.0009)  256=(0.4322, 0.0961, 0.0216)
IoU32: 0.5944  IoU64: 0.6718  IoU128: 0.7134  IoU256: 0.7473  IoUfinal: 0.7506
Recovery 32->64: 0.3878  64->128: 0.3459  128->256: 0.2621  256->final: 0.0351
```

Epoch 82 (TE1):
```
mIoU:     0.65751715
mIoU@0.5: 0.66229224
S-measure: 0.81262996
F-measure (adaptive/mean/max): 0.74968359 / 0.75999907 / 0.76755066
Weighted F-measure: 0.71512004
E-measure (adaptive/mean/max): 0.85534749 / 0.85328048 / 0.85665871
MAE:      0.06572050
HCE:      133.7

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=6.8 semantic_backfill_tiles=6.8 final_selected_tiles=128.0
```

Epoch 82 (TE1-4):
```
mIoU:     0.73014013
mIoU@0.5: 0.73603543
S-measure: 0.84829168
F-measure (adaptive/mean/max): 0.81669960 / 0.81995221 / 0.82880316
Weighted F-measure: 0.78619659
E-measure (adaptive/mean/max): 0.89974014 / 0.89661150 / 0.90075658
MAE:      0.05566565
HCE:      1003.5

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=5.9 semantic_backfill_tiles=5.9 final_selected_tiles=128.0
```

Stats:
```
epoch=082 train_final_bce=0.0169 train_final_iou=0.0495 train_final_ssim=0.2153 train_localized_bce=0.0847 train_localized_ssim=0.2149 train_refinement_loss=0.1922 train_final_global_loss=0.0955 train_final_loss=0.1916 train_refinement_region_fraction=0.1784 train_ssim_region_fraction=0.2773 train_gate64_mean=0.6665 train_gate128_mean=0.8861 train_gate256_mean=0.6976 train_detail_tile_loss=0.8470 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4661 train_detail_tile_recall=0.8541 train_detail_tile_precision=0.4628 train_detail_supported_tiles=0.7016 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.4 semantic_backfill_tiles=6.4 final_selected_tiles=128.0
epoch=082 eval_loss=3.0772 eval_iou=0.7520 eval_dice=0.8585 eval_gate64_mean=0.6387 eval_gate128_mean=0.8503 eval_gate256_mean=0.6827 eval_detail_tile_loss=0.9015 eval_detail_tile_recall=0.8469 eval_detail_tile_precision=0.4764 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.4882 eval_detail_supported_tiles=0.7532 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=5.9 semantic_backfill_tiles=5.9 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4315, 0.2707, 0.1238)  128=(0.1211, 0.0390, 0.0014)  256=(0.7164, 0.0598, 0.0275)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4667, 0.3187, 0.1599)  128=(0.1959, 0.0701, 0.0029)  256=(0.6936, 0.0982, 0.0416)
IoU32: 0.6150  IoU64: 0.6807  IoU128: 0.7187  IoU256: 0.7498  IoUfinal: 0.7520
Recovery 32->64: 0.3233  64->128: 0.2910  128->256: 0.2270  256->final: 0.0254
```

## Weight Decay Reduction

Reduce encoder weight decay from 0.05 to 0.01; decoder weight decay remains unchanged.

Results:

Epoch 10 (TE1):
```
mIoU:     0.63768309
mIoU@0.5: 0.64161125
S-measure: 0.79768375
F-measure (adaptive/mean/max): 0.72246504 / 0.73174622 / 0.73989784
Weighted F-measure: 0.68952228
E-measure (adaptive/mean/max): 0.84761517 / 0.84820736 / 0.85259048
MAE:      0.06869611
HCE:      186.8
```

Stats:
```
epoch=010 train_final_bce=0.0827 train_final_iou=0.1716 train_final_ssim=0.2714 train_localized_bce=0.3247 train_localized_ssim=0.3454 train_refinement_loss=0.4974 train_final_global_loss=0.2364 train_final_loss=0.4851 train_refinement_region_fraction=0.1913 train_ssim_region_fraction=0.2861 train_gate64_mean=0.4499 train_gate128_mean=0.7069 train_gate256_mean=0.7471 train_detail_tile_loss=0.9485 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4711 train_detail_tile_recall=0.7994 train_detail_tile_precision=0.4359 train_detail_supported_tiles=0.6900 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.5 semantic_backfill_tiles=6.5 final_selected_tiles=128.0
epoch=010 eval_loss=2.2987 eval_iou=0.7212 eval_dice=0.8380 eval_gate64_mean=0.4693 eval_gate128_mean=0.6876 eval_gate256_mean=0.7156 eval_detail_tile_loss=0.9810 eval_detail_tile_recall=0.7887 eval_detail_tile_precision=0.4624 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.4739 eval_detail_supported_tiles=0.8054 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=8.1 semantic_backfill_tiles=8.1 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.9429, 0.4690, 0.2576)  128=(0.6001, 0.0413, 0.0003)  256=(0.3789, 0.0333, 0.0040)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.9327, 0.4486, 0.2303)  128=(0.6808, 0.0563, 0.0003)  256=(0.5177, 0.0622, 0.0075)
IoU32: 0.5318  IoU64: 0.6317  IoU128: 0.6805  IoU256: 0.7194  IoUfinal: 0.7212
Recovery 32->64: 0.4653  64->128: 0.3925  128->256: 0.2913  256->final: 0.0450
```

Epoch 15 (TE1):
```
mIoU:     0.64252331
mIoU@0.5: 0.64668242
S-measure: 0.80357135
F-measure (adaptive/mean/max): 0.73557785 / 0.74610092 / 0.75498780
Weighted F-measure: 0.70124660
E-measure (adaptive/mean/max): 0.85288533 / 0.85126723 / 0.85468679
MAE:      0.06567677
HCE:      176.2
```

Stats:
```
epoch=015 train_final_bce=0.0673 train_final_iou=0.1430 train_final_ssim=0.2573 train_localized_bce=0.2723 train_localized_ssim=0.3175 train_refinement_loss=0.4311 train_final_global_loss=0.2031 train_final_loss=0.4186 train_refinement_region_fraction=0.1877 train_ssim_region_fraction=0.2820 train_gate64_mean=0.4794 train_gate128_mean=0.6736 train_gate256_mean=0.7295 train_detail_tile_loss=0.9326 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4905 train_detail_tile_recall=0.8267 train_detail_tile_precision=0.4320 train_detail_supported_tiles=0.7096 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.5 semantic_backfill_tiles=6.5 final_selected_tiles=128.0
epoch=015 eval_loss=2.4537 eval_iou=0.7285 eval_dice=0.8430 eval_gate64_mean=0.4775 eval_gate128_mean=0.6718 eval_gate256_mean=0.7203 eval_detail_tile_loss=0.9634 eval_detail_tile_recall=0.8271 eval_detail_tile_precision=0.4501 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.5089 eval_detail_supported_tiles=0.8206 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=7.7 semantic_backfill_tiles=7.7 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.8584, 0.4257, 0.2443)  128=(0.7350, 0.0789, 0.0007)  256=(0.4474, 0.0490, 0.0065)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.8999, 0.4323, 0.2299)  128=(0.7563, 0.0733, 0.0006)  256=(0.4530, 0.0719, 0.0129)
IoU32: 0.5650  IoU64: 0.6435  IoU128: 0.6892  IoU256: 0.7249  IoUfinal: 0.7285
Recovery 32->64: 0.4318  64->128: 0.3750  128->256: 0.2720  256->final: 0.0430
```

Checkpoint 28 (TE1):
```
mIoU:     0.65977393
mIoU@0.5: 0.66425088
S-measure: 0.81197590
F-measure (adaptive/mean/max): 0.73995634 / 0.74905792 / 0.75637330
Weighted F-measure: 0.70944696
E-measure (adaptive/mean/max): 0.85167238 / 0.85111986 / 0.85469144
MAE:      0.06516061
HCE:      154.3
```

Stats:
```
epoch=028 train_final_bce=0.0328 train_final_iou=0.0809 train_final_ssim=0.2302 train_localized_bce=0.1506 train_localized_ssim=0.2592 train_refinement_loss=0.2802 train_final_global_loss=0.1308 train_final_loss=0.2709 train_refinement_region_fraction=0.1801 train_ssim_region_fraction=0.2727 train_gate64_mean=0.5654 train_gate128_mean=0.7379 train_gate256_mean=0.7464 train_detail_tile_loss=0.9083 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4833 train_detail_tile_recall=0.8349 train_detail_tile_precision=0.4401 train_detail_supported_tiles=0.7116 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.6 semantic_backfill_tiles=6.6 final_selected_tiles=128.0
epoch=028 eval_loss=2.5186 eval_iou=0.7532 eval_dice=0.8593 eval_gate64_mean=0.5620 eval_gate128_mean=0.7216 eval_gate256_mean=0.7177 eval_detail_tile_loss=0.9518 eval_detail_tile_recall=0.8200 eval_detail_tile_precision=0.4590 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.4927 eval_detail_supported_tiles=0.8183 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=8.0 semantic_backfill_tiles=8.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.6218, 0.3357, 0.2156)  128=(0.4064, 0.0484, 0.0003)  256=(0.3455, 0.0547, 0.0133)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.6324, 0.3641, 0.2074)  128=(0.4605, 0.0663, 0.0003)  256=(0.4131, 0.1006, 0.0236)
IoU32: 0.6044  IoU64: 0.6783  IoU128: 0.7176  IoU256: 0.7504  IoUfinal: 0.7532
Recovery 32->64: 0.3947  64->128: 0.3473  128->256: 0.2568  256->final: 0.0363
```

Epoch 44 (TE1):
```
mIoU:     0.66295226
mIoU@0.5: 0.66760802
S-measure: 0.81708094
F-measure (adaptive/mean/max): 0.75495230 / 0.76401919 / 0.77077577
Weighted F-measure: 0.72012331
E-measure (adaptive/mean/max): 0.85804360 / 0.85434436 / 0.85774830
MAE:      0.06250581
HCE:      146.3

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=8.8 semantic_backfill_tiles=8.8 final_selected_tiles=128.0
```

Epoch 44 (TE1-4):
```
mIoU:     0.73384567
mIoU@0.5: 0.73953610
S-measure: 0.85096505
F-measure (adaptive/mean/max): 0.82224812 / 0.82516991 / 0.83309456
Weighted F-measure: 0.79133237
E-measure (adaptive/mean/max): 0.90379078 / 0.89963025 / 0.90384508
MAE:      0.05346960
HCE:      1059.9

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=8.1 semantic_backfill_tiles=8.1 final_selected_tiles=128.0
```

Stats:
```
epoch=044 train_final_bce=0.0242 train_final_iou=0.0630 train_final_ssim=0.2221 train_localized_bce=0.1148 train_localized_ssim=0.2369 train_refinement_loss=0.2332 train_final_global_loss=0.1113 train_final_loss=0.2279 train_refinement_region_fraction=0.1787 train_ssim_region_fraction=0.2712 train_gate64_mean=0.6271 train_gate128_mean=0.8116 train_gate256_mean=0.7268 train_detail_tile_loss=0.8815 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4751 train_detail_tile_recall=0.8440 train_detail_tile_precision=0.4519 train_detail_supported_tiles=0.7129 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.6 semantic_backfill_tiles=6.6 final_selected_tiles=128.0
epoch=044 eval_loss=2.8211 eval_iou=0.7593 eval_dice=0.8632 eval_gate64_mean=0.6229 eval_gate128_mean=0.7838 eval_gate256_mean=0.7310 eval_detail_tile_loss=0.9259 eval_detail_tile_recall=0.8377 eval_detail_tile_precision=0.4666 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.4935 eval_detail_supported_tiles=0.8126 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=8.1 semantic_backfill_tiles=8.1 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4809, 0.3051, 0.1714)  128=(0.2047, 0.0368, 0.0003)  256=(0.3675, 0.0590, 0.0216)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4871, 0.3203, 0.1731)  128=(0.2813, 0.0625, 0.0006)  256=(0.3310, 0.0846, 0.0273)
IoU32: 0.6146  IoU64: 0.6844  IoU128: 0.7235  IoU256: 0.7566  IoUfinal: 0.7593
Recovery 32->64: 0.3544  64->128: 0.3077  128->256: 0.2444  256->final: 0.0319
```

## Subsystem learning-rate schedules

- Split training parameters into persistent encoder, dense semantic, detail proposer, and
  sparse refiner/routing optimizer groups without changing the base learning rates or weight
  decays.
- Added inclusive epoch-threshold LR multipliers, in-place LR updates, zero-multiplier
  freezing/reactivation, and composition with the existing Swin stage unfreeze policy.
- Applied the same schedule and resume behavior to single-GPU and DDP training, including
  per-epoch LR, frozen-state, and trainable-parameter logging.
- Added schedule, gradient freezing, stage composition, resume-epoch, and optimizer coverage
  tests.

Epoch 19 (TE1):
```
mIoU:     0.64356916
mIoU@0.5: 0.64778688
S-measure: 0.80198790
F-measure (adaptive/mean/max): 0.72840918 / 0.73737078 / 0.74456787
Weighted F-measure: 0.69561581
E-measure (adaptive/mean/max): 0.84310043 / 0.84090724 / 0.84428824
MAE:      0.06867250
HCE:      170.1

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=9.0 semantic_backfill_tiles=9.0 final_selected_tiles=128.0
```

Stats:
```
epoch=019 train_final_bce=0.0480 train_final_iou=0.1103 train_final_ssim=0.2425 train_localized_bce=0.2106 train_localized_ssim=0.2883 train_refinement_loss=0.3548 train_final_global_loss=0.1638 train_final_loss=0.3412 train_refinement_region_fraction=0.1834 train_ssim_region_fraction=0.2766 train_gate64_mean=0.5106 train_gate128_mean=0.6916 train_gate256_mean=0.7479 train_detail_tile_loss=0.9236 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4873 train_detail_tile_recall=0.8299 train_detail_tile_precision=0.4362 train_detail_supported_tiles=0.7101 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.5 semantic_backfill_tiles=6.5 final_selected_tiles=128.0
epoch=019 eval_loss=2.4153 eval_iou=0.7326 eval_dice=0.8456 eval_gate64_mean=0.5244 eval_gate128_mean=0.6852 eval_gate256_mean=0.7112 eval_detail_tile_loss=0.9605 eval_detail_tile_recall=0.8106 eval_detail_tile_precision=0.4618 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.4858 eval_detail_supported_tiles=0.8250 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=8.1 semantic_backfill_tiles=8.1 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.7971, 0.3740, 0.2281)  128=(0.6515, 0.0631, 0.0004)  256=(0.3783, 0.0513, 0.0084)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7503, 0.3750, 0.2211)  128=(0.6342, 0.0807, 0.0003)  256=(0.4706, 0.1216, 0.0245)
IoU32: 0.5865  IoU64: 0.6593  IoU128: 0.6993  IoU256: 0.7291  IoUfinal: 0.7326
Recovery 32->64: 0.3955  64->128: 0.3534  128->256: 0.2674  256->final: 0.0444
```

Epoch 20 (TE1):
```
mIoU:     0.65469221
mIoU@0.5: 0.65909948
S-measure: 0.80845166
F-measure (adaptive/mean/max): 0.74225353 / 0.75069744 / 0.75739139
Weighted F-measure: 0.70851710
E-measure (adaptive/mean/max): 0.85163485 / 0.85001373 / 0.85339065
MAE:      0.06549121
HCE:      162.2

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=9.2 semantic_backfill_tiles=9.2 final_selected_tiles=128.0
```

Stats:
```
epoch=020 train_final_bce=0.0376 train_final_iou=0.0933 train_final_ssim=0.2358 train_localized_bce=0.1726 train_localized_ssim=0.2732 train_refinement_loss=0.3092 train_final_global_loss=0.1431 train_final_loss=0.2978 train_refinement_region_fraction=0.1811 train_ssim_region_fraction=0.2740 train_gate64_mean=0.5262 train_gate128_mean=0.6923 train_gate256_mean=0.7714 train_detail_tile_loss=0.9202 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4844 train_detail_tile_recall=0.8278 train_detail_tile_precision=0.4362 train_detail_supported_tiles=0.7089 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.6 semantic_backfill_tiles=6.6 final_selected_tiles=128.0
epoch=020 eval_loss=2.5374 eval_iou=0.7412 eval_dice=0.8514 eval_gate64_mean=0.5312 eval_gate128_mean=0.6723 eval_gate256_mean=0.7552 eval_detail_tile_loss=0.9553 eval_detail_tile_recall=0.8298 eval_detail_tile_precision=0.4544 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.5054 eval_detail_supported_tiles=0.8473 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=8.6 semantic_backfill_tiles=8.6 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.7510, 0.3531, 0.2226)  128=(0.6383, 0.0648, 0.0003)  256=(0.3039, 0.0463, 0.0073)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7191, 0.3731, 0.2171)  128=(0.7134, 0.0893, 0.0005)  256=(0.3541, 0.0709, 0.0102)
IoU32: 0.5927  IoU64: 0.6661  IoU128: 0.7061  IoU256: 0.7381  IoUfinal: 0.7412
Recovery 32->64: 0.3991  64->128: 0.3455  128->256: 0.2594  256->final: 0.0395
```

Epoch 24 (TE1):
```
mIoU:     0.66228850
mIoU@0.5: 0.66678208
S-measure: 0.81574443
F-measure (adaptive/mean/max): 0.75349979 / 0.76254818 / 0.76955090
Weighted F-measure: 0.71917603
E-measure (adaptive/mean/max): 0.85959770 / 0.85766873 / 0.86108387
MAE:      0.06203071
HCE:      161.2

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=8.7 semantic_backfill_tiles=8.7 final_selected_tiles=128.0
```

Stats:
```
epoch=024 train_final_bce=0.0315 train_final_iou=0.0828 train_final_ssim=0.2312 train_localized_bce=0.1486 train_localized_ssim=0.2627 train_refinement_loss=0.2800 train_final_global_loss=0.1307 train_final_loss=0.2707 train_refinement_region_fraction=0.1799 train_ssim_region_fraction=0.2725 train_gate64_mean=0.5223 train_gate128_mean=0.6798 train_gate256_mean=0.7722 train_detail_tile_loss=0.9158 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4887 train_detail_tile_recall=0.8334 train_detail_tile_precision=0.4371 train_detail_supported_tiles=0.7129 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.6 semantic_backfill_tiles=6.6 final_selected_tiles=128.0
epoch=024 eval_loss=2.4427 eval_iou=0.7544 eval_dice=0.8600 eval_gate64_mean=0.5029 eval_gate128_mean=0.6635 eval_gate256_mean=0.7263 eval_detail_tile_loss=0.9486 eval_detail_tile_recall=0.8525 eval_detail_tile_precision=0.4446 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.5294 eval_detail_supported_tiles=0.8462 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=8.0 semantic_backfill_tiles=8.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.7669, 0.3587, 0.2237)  128=(0.7405, 0.0675, 0.0003)  256=(0.3388, 0.0538, 0.0072)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.8157, 0.4055, 0.2284)  128=(0.7715, 0.0979, 0.0006)  256=(0.4588, 0.0962, 0.0144)
IoU32: 0.5986  IoU64: 0.6717  IoU128: 0.7158  IoU256: 0.7516  IoUfinal: 0.7544
Recovery 32->64: 0.4027  64->128: 0.3602  128->256: 0.2801  256->final: 0.0354
```

Epoch 54 (TE1):
```
mIoU:     0.66230501
mIoU@0.5: 0.66674566
S-measure: 0.81476488
F-measure (adaptive/mean/max): 0.75007427 / 0.75907943 / 0.76604228
Weighted F-measure: 0.71681661
E-measure (adaptive/mean/max): 0.85800944 / 0.85509713 / 0.85850369
MAE:      0.06241108
HCE:      150.4

Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=7.6 semantic_backfill_tiles=7.6 final_selected_tiles=128.0
```

Epoch 54 (TE1-4):
```
mIoU:     0.73065408
mIoU@0.5: 0.73606909
S-measure: 0.84879066
F-measure (adaptive/mean/max): 0.81754067 / 0.82023999 / 0.82810328
Weighted F-measure: 0.78687647
E-measure (adaptive/mean/max): 0.90249394 / 0.89892983 / 0.90304339
MAE:      0.05410776
HCE:      1097.7

Time: 3323.84s
Inference time: 1245.9446s
Routing: detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 overlap_tiles=6.9 semantic_backfill_tiles=6.9 final_selected_tiles=128.0
```

Epoch 54 (TE1, `max_refine_fraction=0.25`)
```
mIoU:     0.66288453
mIoU@0.5: 0.66746846
S-measure: 0.81544063
F-measure (adaptive/mean/max): 0.74996769 / 0.75896697 / 0.76582485
Weighted F-measure: 0.71682081
E-measure (adaptive/mean/max): 0.85783506 / 0.85529301 / 0.85873261
MAE:      0.06247350
HCE:      144.3

Time: 748.89s
Inference time: 444.4573s
Routing: detail_quota_fraction=0.250 detail_quota_tiles=64.0 semantic_quota_tiles=192.0 unique_detail_tiles=64.0 unique_semantic_tiles=192.0 overlap_tiles=27.1 semantic_backfill_tiles=27.1 final_selected_tiles=256.0
```

---

Epoch 54 (TE1, `max_refine_fraction=0.125, detail_quota_fraction=0.0`)
```
mIoU:     0.66236486
mIoU@0.5: 0.66681685
S-measure: 0.81479479
F-measure (adaptive/mean/max): 0.75003720 / 0.75903454 / 0.76600853
Weighted F-measure: 0.71680428
E-measure (adaptive/mean/max): 0.85793943 / 0.85523097 / 0.85866026
MAE:      0.06240727
HCE:      149.6

Routing: detail_quota_fraction=0.000 detail_quota_tiles=0.0 semantic_quota_tiles=128.0 unique_detail_tiles=0.0 unique_semantic_tiles=128.0 overlap_tiles=0.0 semantic_backfill_tiles=0.0 final_selected_tiles=128.0
```

Epoch 54 (TE1, `max_refine_fraction=0.125, detail_quota_fraction=0.125`)
```
mIoU:     0.66236610
mIoU@0.5: 0.66681792
S-measure: 0.81476128
F-measure (adaptive/mean/max): 0.75006828 / 0.75908374 / 0.76605518
Weighted F-measure: 0.71684068
E-measure (adaptive/mean/max): 0.85799798 / 0.85519872 / 0.85861896
MAE:      0.06240877
HCE:      149.9

Time: 707.50s
Inference time: 360.3023s
Routing: detail_quota_fraction=0.125 detail_quota_tiles=16.0 semantic_quota_tiles=112.0 unique_detail_tiles=16.0 unique_semantic_tiles=112.0 overlap_tiles=4.5 semantic_backfill_tiles=4.5 final_selected_tiles=128.0
```

Epoch 54 (TE1, `max_refine_fraction=0.1875, detail_quota_fraction=0.0`)
```
mIoU:     0.66287492
mIoU@0.5: 0.66741616
S-measure: 0.81534584
F-measure (adaptive/mean/max): 0.75022055 / 0.75921324 / 0.76610125
Weighted F-measure: 0.71703487
E-measure (adaptive/mean/max): 0.85798286 / 0.85539956 / 0.85883753
MAE:      0.06240877
HCE:      145.8

Routing: detail_quota_fraction=0.000 detail_quota_tiles=0.0 semantic_quota_tiles=192.0 unique_detail_tiles=0.0 unique_semantic_tiles=192.0 overlap_tiles=0.0 semantic_backfill_tiles=0.0 final_selected_tiles=192.0
```

Epoch 54 (TE1, `max_refine_fraction=0.1875, detail_quota_fraction=0.125`)
```
mIoU:     0.66281415
mIoU@0.5: 0.66735679
S-measure: 0.81530769
F-measure (adaptive/mean/max): 0.75017151 / 0.75916890 / 0.76605736
Weighted F-measure: 0.71697475
E-measure (adaptive/mean/max): 0.85790099 / 0.85530034 / 0.85873845
MAE:      0.06240335
HCE:      146.0

Routing: detail_quota_fraction=0.125 detail_quota_tiles=24.0 semantic_quota_tiles=168.0 unique_detail_tiles=24.0 unique_semantic_tiles=168.0 overlap_tiles=9.7 semantic_backfill_tiles=9.7 final_selected_tiles=192.0
```

---

Stats:
```
epoch=054 train_final_bce=0.0235 train_final_iou=0.0654 train_final_ssim=0.2234 train_localized_bce=0.1138 train_localized_ssim=0.2411 train_refinement_loss=0.2344 train_final_global_loss=0.1121 train_final_loss=0.2293 train_refinement_region_fraction=0.1786 train_ssim_region_fraction=0.2718 train_gate64_mean=0.5319 train_gate128_mean=0.6773 train_gate256_mean=0.7554 train_detail_tile_loss=0.8921 train_detail_tile_positive_fraction=0.2443 train_predicted_detail_tile_fraction=0.4788 train_detail_tile_recall=0.8403 train_detail_tile_precision=0.4466 train_detail_supported_tiles=0.7113 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=6.6 semantic_backfill_tiles=6.6 final_selected_tiles=128.0
epoch=054 eval_loss=2.7076 eval_iou=0.7551 eval_dice=0.8604 eval_gate64_mean=0.5184 eval_gate128_mean=0.6468 eval_gate256_mean=0.7209 eval_detail_tile_loss=0.9384 eval_detail_tile_recall=0.8257 eval_detail_tile_precision=0.4658 eval_detail_tile_positive_fraction=0.2651 eval_predicted_detail_tile_fraction=0.4882 eval_detail_supported_tiles=0.7689 detail_quota_fraction=0.250 detail_quota_tiles=32.0 semantic_quota_tiles=96.0 unique_detail_tiles=32.0 unique_semantic_tiles=96.0 routing_overlap_tiles=7.0 semantic_backfill_tiles=7.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.7096, 0.3663, 0.2326)  128=(0.7532, 0.0771, 0.0002)  256=(0.3724, 0.0698, 0.0108)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7399, 0.4056, 0.2355)  128=(0.8437, 0.1241, 0.0006)  256=(0.4452, 0.1125, 0.0195)
IoU32: 0.6066  IoU64: 0.6778  IoU128: 0.7189  IoU256: 0.7528  IoUfinal: 0.7551
Recovery 32->64: 0.3862  64->128: 0.3385  128->256: 0.2602  256->final: 0.0287
```

## Removed the half-resolution detail router

- Removed `DetailProposalBranch` and its configuration fields from the model.
- Assigned the full sparse-refinement tile budget to the semantic uncertainty/router score.
- Removed detail-proposal training loss, diagnostics, and FLOP accounting.
- Retained an all-false `detail_selected_tile_mask` compatibility output for inspection tools.
- Filtered obsolete `detail_proposal.*` weights when loading older checkpoints.
- Focused semantic routing and training-loss tests pass. Python compilation passes.
- The existing learning-rate test suite still fails because `train.create_optimizer` is absent.
- Increase tile count from 128 to 192.

Results:

Epoch 29 (TE1):
```
mIoU:     0.66120348
mIoU@0.5: 0.66582649
S-measure: 0.81529472
F-measure (adaptive/mean/max): 0.74453754 / 0.75466827 / 0.76202750
Weighted F-measure: 0.71395783
E-measure (adaptive/mean/max): 0.85544786 / 0.85389483 / 0.85731232
MAE:      0.06431447
HCE:      152.5
```

Stats:
```
epoch=029 train_final_bce=0.0358 train_final_iou=0.0838 train_final_ssim=0.2315 train_localized_bce=0.1323 train_localized_ssim=0.2531 train_refinement_loss=0.2588 train_final_global_loss=0.1355 train_final_loss=0.2649 train_refinement_region_fraction=0.2314 train_ssim_region_fraction=0.3055 train_gate64_mean=0.5332 train_gate128_mean=0.6832 train_gate256_mean=0.7692 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=029 eval_loss=2.3750 eval_iou=0.7484 eval_dice=0.8561 eval_gate64_mean=0.5262 eval_gate128_mean=0.6771 eval_gate256_mean=0.7550 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.7314, 0.3602, 0.2205)  128=(0.6543, 0.0874, 0.0009)  256=(0.2972, 0.0582, 0.0102)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7526, 0.3851, 0.2127)  128=(0.6052, 0.1287, 0.0017)  256=(0.3519, 0.0960, 0.0187)
IoU32: 0.5990  IoU64: 0.6698  IoU128: 0.7103  IoU256: 0.7439  IoUfinal: 0.7484
Recovery 32->64: 0.3863  64->128: 0.3340  128->256: 0.2675  256->final: 0.0565
```

Epoch 32 (TE1):
```
mIoU:     0.65572079
mIoU@0.5: 0.66022321
S-measure: 0.80979653
F-measure (adaptive/mean/max): 0.73733717 / 0.74686524 / 0.75427247
Weighted F-measure: 0.70602900
E-measure (adaptive/mean/max): 0.85196624 / 0.85098008 / 0.85461314
MAE:      0.06568506
HCE:      146.9
```

Stats:
```
epoch=032 train_final_bce=0.0327 train_final_iou=0.0790 train_final_ssim=0.2294 train_localized_bce=0.1220 train_localized_ssim=0.2481 train_refinement_loss=0.2460 train_final_global_loss=0.1296 train_final_loss=0.2526 train_refinement_region_fraction=0.2310 train_ssim_region_fraction=0.3050 train_gate64_mean=0.5445 train_gate128_mean=0.7050 train_gate256_mean=0.7769 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=032 eval_loss=2.3282 eval_iou=0.7486 eval_dice=0.8563 eval_gate64_mean=0.5197 eval_gate128_mean=0.6795 eval_gate256_mean=0.7636 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.7085, 0.3490, 0.2135)  128=(0.5253, 0.0827, 0.0007)  256=(0.2832, 0.0613, 0.0117)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7679, 0.3984, 0.2150)  128=(0.6090, 0.1189, 0.0010)  256=(0.3156, 0.0878, 0.0153)
IoU32: 0.6038  IoU64: 0.6739  IoU128: 0.7131  IoU256: 0.7443  IoUfinal: 0.7486
Recovery 32->64: 0.3911  64->128: 0.3307  128->256: 0.2475  256->final: 0.0517
```

Epoch 43 (TE1):
```
mIoU:     0.66575868
mIoU@0.5: 0.67043144
S-measure: 0.81865575
F-measure (adaptive/mean/max): 0.75261113 / 0.76108397 / 0.76737311
Weighted F-measure: 0.71929514
E-measure (adaptive/mean/max): 0.85759182 / 0.85541607 / 0.85881833
MAE:      0.06321236
HCE:      144.7
```

Stats:
```
epoch=043 train_final_bce=0.0266 train_final_iou=0.0672 train_final_ssim=0.2238 train_localized_bce=0.1030 train_localized_ssim=0.2348 train_refinement_loss=0.2204 train_final_global_loss=0.1162 train_final_loss=0.2264 train_refinement_region_fraction=0.2300 train_ssim_region_fraction=0.3040 train_gate64_mean=0.5535 train_gate128_mean=0.7367 train_gate256_mean=0.7665 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=043 eval_loss=2.4375 eval_iou=0.7565 eval_dice=0.8614 eval_gate64_mean=0.5686 eval_gate128_mean=0.7123 eval_gate256_mean=0.7264 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.7137, 0.3563, 0.1891)  128=(0.3918, 0.0722, 0.0008)  256=(0.2618, 0.0598, 0.0158)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.6743, 0.3584, 0.1625)  128=(0.4456, 0.1143, 0.0015)  256=(0.3587, 0.0994, 0.0297)
IoU32: 0.6149  IoU64: 0.6823  IoU128: 0.7196  IoU256: 0.7531  IoUfinal: 0.7565
Recovery 32->64: 0.3581  64->128: 0.3243  128->256: 0.2493  256->final: 0.0531
```

Epoch 52 (TE1):
```
mIoU:     0.66122607
mIoU@0.5: 0.66598737
S-measure: 0.81383594
F-measure (adaptive/mean/max): 0.74403710 / 0.75373449 / 0.76149399
Weighted F-measure: 0.71259156
E-measure (adaptive/mean/max): 0.85532692 / 0.85458309 / 0.85823536
MAE:      0.06517757
HCE:      138.7
```

Stats:
```
epoch=052 train_final_bce=0.0247 train_final_iou=0.0621 train_final_ssim=0.2216 train_localized_bce=0.0946 train_localized_ssim=0.2287 train_refinement_loss=0.2089 train_final_global_loss=0.1111 train_final_loss=0.2156 train_refinement_region_fraction=0.2298 train_ssim_region_fraction=0.3041 train_gate64_mean=0.5669 train_gate128_mean=0.7783 train_gate256_mean=0.7601 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=052 eval_loss=2.4410 eval_iou=0.7575 eval_dice=0.8620 eval_gate64_mean=0.5458 eval_gate128_mean=0.7550 eval_gate256_mean=0.7328 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.6853, 0.3465, 0.1736)  128=(0.2743, 0.0699, 0.0010)  256=(0.2499, 0.0589, 0.0177)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7536, 0.3831, 0.1592)  128=(0.3396, 0.1038, 0.0014)  256=(0.3300, 0.0993, 0.0307)
IoU32: 0.6179  IoU64: 0.6848  IoU128: 0.7223  IoU256: 0.7534  IoUfinal: 0.7575
Recovery 32->64: 0.3584  64->128: 0.3121  128->256: 0.2505  256->final: 0.0517
```

Epoch 53 (TE1):
```
mIoU:     0.66077256
mIoU@0.5: 0.66548395
S-measure: 0.81579204
F-measure (adaptive/mean/max): 0.75859785 / 0.76736974 / 0.77363374
Weighted F-measure: 0.72079283
E-measure (adaptive/mean/max): 0.86190284 / 0.85827496 / 0.86205552
MAE:      0.06159850
HCE:      146.1
```

Stats:
```
epoch=053 train_final_bce=0.0237 train_final_iou=0.0610 train_final_ssim=0.2213 train_localized_bce=0.0915 train_localized_ssim=0.2278 train_refinement_loss=0.2054 train_final_global_loss=0.1095 train_final_loss=0.2122 train_refinement_region_fraction=0.2298 train_ssim_region_fraction=0.3041 train_gate64_mean=0.5752 train_gate128_mean=0.7839 train_gate256_mean=0.7590 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=053 eval_loss=2.3945 eval_iou=0.7587 eval_dice=0.8628 eval_gate64_mean=0.5498 eval_gate128_mean=0.7471 eval_gate256_mean=0.7235 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.6513, 0.3433, 0.1705)  128=(0.2579, 0.0681, 0.0011)  256=(0.2482, 0.0599, 0.0185)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7660, 0.3826, 0.1351)  128=(0.3605, 0.0988, 0.0016)  256=(0.3401, 0.0994, 0.0296)
IoU32: 0.6143  IoU64: 0.6820  IoU128: 0.7193  IoU256: 0.7548  IoUfinal: 0.7587
Recovery 32->64: 0.3533  64->128: 0.3145  128->256: 0.2581  256->final: 0.0532
```

Epoch 58 (TE1):
```
mIoU:     0.65933308
mIoU@0.5: 0.66400047
S-measure: 0.81437239
F-measure (adaptive/mean/max): 0.75340427 / 0.76334131 / 0.77086011
Weighted F-measure: 0.71834029
E-measure (adaptive/mean/max): 0.85924963 / 0.85646710 / 0.85983626
MAE:      0.06145489
HCE:      137.3
```

Epoch 58 (TE1-4):
```
mIoU:     0.73387975
mIoU@0.5: 0.73981341
S-measure: 0.85202361
F-measure (adaptive/mean/max): 0.82488611 / 0.82842853 / 0.83721803
Weighted F-measure: 0.79365269
E-measure (adaptive/mean/max): 0.90471311 / 0.90057730 / 0.90481771
MAE:      0.05226291
HCE:      995.8
```

Stats:
```
epoch=058 train_final_bce=0.0224 train_final_iou=0.0581 train_final_ssim=0.2200 train_localized_bce=0.0862 train_localized_ssim=0.2242 train_refinement_loss=0.1983 train_final_global_loss=0.1065 train_final_loss=0.2056 train_refinement_region_fraction=0.2297 train_ssim_region_fraction=0.3043 train_gate64_mean=0.5677 train_gate128_mean=0.8030 train_gate256_mean=0.7602 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=058 eval_loss=2.6084 eval_iou=0.7603 eval_dice=0.8638 eval_gate64_mean=0.5789 eval_gate128_mean=0.7797 eval_gate256_mean=0.7459 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.6924, 0.3528, 0.1602)  128=(0.2251, 0.0608, 0.0009)  256=(0.2454, 0.0583, 0.0187)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.6335, 0.3695, 0.1504)  128=(0.2960, 0.0974, 0.0020)  256=(0.3035, 0.0986, 0.0324)
IoU32: 0.6158  IoU64: 0.6849  IoU128: 0.7234  IoU256: 0.7556  IoUfinal: 0.7603
Recovery 32->64: 0.3636  64->128: 0.3067  128->256: 0.2491  256->final: 0.0496
```

# Scaling up: Use the augmentation script

I just ran the augmentation script for the data. I also experimented around with making the last layer
recurrent on its own outputs like the 256 side outputs to scale to 4096x4096 cheaply.

Results:

Epoch 18 (TE1):
```
mIoU:     0.66072110
mIoU@0.5: 0.66542862
S-measure: 0.81401198
F-measure (adaptive/mean/max): 0.74373737 / 0.75264020 / 0.75951230
Weighted F-measure: 0.71126272
E-measure (adaptive/mean/max): 0.85269442 / 0.85144085 / 0.85501254
MAE:      0.06572499
HCE:      128.8
```

Epoch 18 (TE1-4):
```
mIoU:     0.73300572
mIoU@0.5: 0.73910009
S-measure: 0.84963016
F-measure (adaptive/mean/max): 0.81653752 / 0.81915388 / 0.82706400
Weighted F-measure: 0.78622875
E-measure (adaptive/mean/max): 0.90119826 / 0.89805594 / 0.90232660
MAE:      0.05520873
HCE:      964.0
```

Epoch 18 (TE1, 1-step recurrent to 4096):
```
mIoU:     0.66225453
mIoU@0.5: 0.66290407
S-measure: 0.81122624
F-measure (adaptive/mean/max): 0.75037034 / 0.75154407 / 0.75582763
Weighted F-measure: 0.71078376
E-measure (adaptive/mean/max): 0.85505279 / 0.85302829 / 0.85588437
MAE:      0.06543266
HCE:      122.6
```

Epoch 18 (TE1-4, 1-step recurrent to 4096):
```
mIoU:     0.73905823
mIoU@0.5: 0.74001685
S-measure: 0.84802144
F-measure (adaptive/mean/max): 0.82266776 / 0.82195339 / 0.82645445
Weighted F-measure: 0.78988207
E-measure (adaptive/mean/max): 0.90281859 / 0.90011558 / 0.90289622
MAE:      0.05411098
HCE:      917.2
```

Stats:
```
epoch=018 train_final_bce=0.0182 train_final_iou=0.0487 train_final_ssim=0.2151 train_localized_bce=0.0706 train_localized_ssim=0.2101 train_refinement_loss=0.1757 train_final_global_loss=0.0964 train_final_loss=0.1842 train_refinement_region_fraction=0.2296 train_ssim_region_fraction=0.3068 train_gate64_mean=0.6309 train_gate128_mean=0.8228 train_gate256_mean=0.6893 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=018 eval_loss=2.6165 eval_iou=0.7556 eval_dice=0.8608 eval_gate64_mean=0.6102 eval_gate128_mean=0.7959 eval_gate256_mean=0.6631 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4002, 0.3004, 0.2608)  128=(0.2036, 0.0895, 0.0110)  256=(0.7551, 0.0579, 0.0164)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4431, 0.3260, 0.2679)  128=(0.2867, 0.1330, 0.0131)  256=(0.8477, 0.0988, 0.0246)
IoU32: 0.6165  IoU64: 0.6844  IoU128: 0.7188  IoU256: 0.7521  IoUfinal: 0.7556
Recovery 32->64: 0.3400  64->128: 0.2917  128->256: 0.2386  256->final: 0.0442
```

Epoch 25 (TE1):
```
mIoU:     0.66940583
mIoU@0.5: 0.67429301
S-measure: 0.82204233
F-measure (adaptive/mean/max): 0.75862329 / 0.76826632 / 0.77544724
Weighted F-measure: 0.72492029
E-measure (adaptive/mean/max): 0.86182005 / 0.86118833 / 0.86469635
MAE:      0.06053974
HCE:      129.5
```

Epoch 25 (TE1-4):
```
mIoU:     0.73475442
mIoU@0.5: 0.74073824
S-measure: 0.85177526
F-measure (adaptive/mean/max): 0.82291060 / 0.82589342 / 0.83411359
Weighted F-measure: 0.79141353
E-measure (adaptive/mean/max): 0.90452698 / 0.90169287 / 0.90584426
MAE:      0.05309100
HCE:      970.3
```

Epoch 25 (TE1, 1-step recurrent to 4096, untrained):
```
mIoU:     0.66959990
mIoU@0.5: 0.67025593
S-measure: 0.81813900
F-measure (adaptive/mean/max): 0.76484647 / 0.76633702 / 0.77083813
Weighted F-measure: 0.72317085
E-measure (adaptive/mean/max): 0.86321580 / 0.86142395 / 0.86434924
MAE:      0.06031807
HCE:      119.9
```

Stats:
```
epoch=025 train_final_bce=0.0144 train_final_iou=0.0412 train_final_ssim=0.2114 train_localized_bce=0.0561 train_localized_ssim=0.1977 train_refinement_loss=0.1550 train_final_global_loss=0.0879 train_final_loss=0.1653 train_refinement_region_fraction=0.2316 train_ssim_region_fraction=0.3201 train_gate64_mean=0.6583 train_gate128_mean=0.8666 train_gate256_mean=0.6893 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=025 eval_loss=2.8508 eval_iou=0.7560 eval_dice=0.8610 eval_gate64_mean=0.6316 eval_gate128_mean=0.8216 eval_gate256_mean=0.6936 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3592, 0.2893, 0.2588)  128=(0.1315, 0.0477, 0.0014)  256=(0.7701, 0.0501, 0.0140)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.3983, 0.3057, 0.2586)  128=(0.2165, 0.0881, 0.0033)  256=(0.7656, 0.0781, 0.0186)
IoU32: 0.6203  IoU64: 0.6854  IoU128: 0.7191  IoU256: 0.7527  IoUfinal: 0.7560
Recovery 32->64: 0.3260  64->128: 0.2743  128->256: 0.2336  256->final: 0.0364
```

## Frozen recurrent refinement evaluation

Added `evaluate_recurrent.py` without modifying `model.py` or `evaluate.py`. It reuses
the baseline checkpoint loader, dataset pairing, metric process pool, and evaluation
settings. The encoder, decoder, and original sparse refinement run once at 1024.
The corrected logits then feed additional sparse refinement passes using the same
refiner weights, cached projected semantics/context/router, and original-image detail.

Defaults are `OUTPUT_IMAGE_SIZE = 4096`, `RESOLUTION_STEPS = 1`,
`MAX_REFINE_FRACTION = 0.1875`, and `TILE_BATCH_SIZE = 64`. Two resolution steps give
1024 -> 2048 -> 4096; additional steps use geometrically spaced, tile-aligned sizes.
The extra-pass fraction is independent of the checkpoint's original core fraction,
and zero disables extra corrections while preserving output upsampling. Routing is
recomputed at every added resolution from inherited logit uncertainty and the cached
router. With default 32-pixel tiles, the 4096 pass selects 3072 of 16384 tiles.

Selected image patches include extra context for the detail stem. Cached feature
patches are sampled directly rather than materializing full-resolution semantic
features or unfolding every high-resolution tile. Corrections are computed in bounded
batches against the same inherited prediction, then written to a separate output.
Evaluation is eager and reports average selected-tile counts for each resolution.

Validation: seven CPU unittest checks passed, covering schedules, spatial sampling
and halos, sparse correction placement, recurrence feedback, zero fraction, actual
refiner batch equivalence, and a reduced-size end-to-end model evaluation returning
the original rectangular image dimensions. Run with
`.venv/bin/python evaluate_recurrent.py`. CUDA was unavailable in this session;
full 1024 -> 4096 checkpoint evaluation, GPU memory use, and accuracy remain untested.
This experiment changes the refiner input distribution and can worsen predictions.

Added `USE_RECURRENT = False` to `visual_inspect.py`, with `OUTPUT_IMAGE_SIZE`,
`RESOLUTION_STEPS`, `MAX_REFINE_FRACTION`, and `TILE_BATCH_SIZE` initialized from
the current recurrent evaluation settings (4096, 2, 0.1875, and 64). Set the flag
to true to run the core at `IMAGE_SIZE = 1024` and inspect recurrent predictions.
The existing image outputs, side predictions, and mask smoothing remain available.
The selected-tile overlay shows the final resolution's selections, and stdout
reports selected-tile counts for the core and each recurrent pass.

Extracted `predict_recurrent` in `evaluate_recurrent.py` so evaluation and inspection
share core execution, preprocessing, refinement, and routing outputs without rerunning
the encoder. The core model is unchanged. Recurrent inspection uses evaluation's
ImageNet normalization; disabled inspection retains its original maximum-intensity
normalization. Comparing these modes therefore also includes a preprocessing difference.

Validation: eight CPU tests passed, including reduced-size recurrent visual inspection
with NumPy input, two resolution steps, rectangular output dimensions, all four side
predictions, final-pass tile overlays, and the disabled flag taking the original path.
Zero refinement also produces an empty overlay. Full-resolution CUDA execution remains
untested because CUDA is unavailable in this session.

**Results**

Doing a quick test on a mid-run checkpoint:

Epoch 17 (TE1):
```
mIoU:     0.65974198
mIoU@0.5: 0.66440453
S-measure: 0.81345279
F-measure (adaptive/mean/max): 0.74260868 / 0.75161488 / 0.75922260
Weighted F-measure: 0.71002835
E-measure (adaptive/mean/max): 0.85195649 / 0.85062787 / 0.85433053
MAE:      0.06432818
HCE:      128.9
```

Epoch 17 (TE1, 1-step recurrent to 4096):
```
mae: 0.06421423
iou_at: 0.66368973
f_measure (adaptive/mean/max): 0.74983574 / 0.75120020 / 0.75603880
iou: 0.66305880
s_measure: 0.81134789
e_measure (adaptive/mean/max): 0.85345380 / 0.85139677 / 0.85463245
hce: 123.34000000
weighted_f_measure: 0.71087585
Time: 2934.75s; inference: 2879.0119s
```

Epoch 17 (TE1, 2-step recurrent to 4096):
```
mIoU:     0.64962375
mIoU@0.5: 0.65019351
S-measure: 0.80330758
F-measure (adaptive/mean/max): 0.73578643 / 0.73733632 / 0.74387269
Weighted F-measure: 0.69734073
E-measure (adaptive/mean/max): 0.85013119 / 0.84907300 / 0.85410504
MAE:      0.06510040
HCE:      139.3
```

So, there are some gains to be made by recurrence, but false positives get amplified with depth.
Therefore, the logical conclusion is that the next step of this aspect of the experiment is fine-tuning.
As-is, there is potential, but this layer is not used to ingesting its own outputs, which are different
from that of the normal 256 side outputs. The 256 side outputs are nearly 1024-length outputs because of
a quirk of the loss calculation that has effectively increased the predicted resolution. So, either the
refiner layer needs to be trained similarly, or just fine-tuned directly to be recurrent. Realistically,
a single step of 4x on the side length makes the most sense for DIS, which isn't quite to the same average
resolution of the skin segmentation dataset. 

## Recurrent final-refiner fine-tuning

Added `train_recurrent.py`, following the module-constant configuration and epoch logging
pattern in `train.py`. It reuses base dataset paths, paired augmentation, CUDA configuration,
loss weights, gradient clipping, and run logging. Only the final `model.refiner` module is
trainable. The encoder, decoder, detail stem, and semantic/context projections are frozen;
core modules remain in evaluation mode to disable stochastic encoder behavior.

The default core remains 1024x1024, with one additional recurrent pass at 4096x4096. Following
clarification of the training objective, both the core final-refiner prediction (upsampled
to 4096) and the recurrent prediction receive the shared full-image BCE + soft IoU + SSIM
loss against the 4096 target. These losses are summed, with one optimizer update per image.
Earlier-pass predictions are detached: recurrence supplies inputs, but the later pass's
loss does not backpropagate through the earlier pass. Optional additional resolution steps
also receive full-image supervision at the final training resolution.

For the original RTX 3060 with 12 GB VRAM, defaults use BF16, TF32, fused AdamW, batch size
one, 64 selected tiles per replay batch, and one prefetched batch per data worker. Training
first obtains detached predictions and differentiates each full-resolution loss with respect
to its prediction. It then replays selected refiner tile batches and backpropagates the
corresponding prediction gradients. This keeps the full-image objective while bounding
refiner activation memory. The cost is additional refiner forward work; the full-resolution
SSIM loss also remains computationally expensive. No training-speed or peak-memory claims
have been measured on CUDA. Compilation is optional and off by default.

Extracted the recurrent patch assembly into `evaluate_recurrent.refinement_patches`, shared
by training and evaluation. Recurrent output insertion now uses batched tensor indexing
instead of copying tile indices to the CPU and writing one tile at a time.

Default resume prefers `checkpoints_recurrent/best.pt`, falling back to the original
`checkpoints/best.pt` on first use. Base checkpoints initialize a fresh refiner optimizer
and fine-tuning epoch counter; recurrent checkpoints restore optimizer, epoch, global step,
and best validation IoU. Output resolution, pass count, and refinement fraction must match
on recurrent resume. Checkpoints retain the original core ModelConfig and full-model state,
so existing evaluation loading works. Fine-tuning saves separate `best.pt` and `latest.pt`
files under `checkpoints_recurrent`, leaving base training checkpoints available. README
now documents invocation, settings, evaluation checkpoint selection, and replay tradeoffs.

Validation: 12 recurrent CPU tests pass. New tests verify replay gradients against ordinary
backpropagation through the sum of both complete image losses, unchanged frozen parameters
after an optimizer update, identical training/validation predictions without updates,
no validation gradients, full training-resolution supervision for every resolution pass,
default best-checkpoint selection, and evaluator-compatible checkpoint loading. Python
compilation and the changed README whitespace check pass. The broader test run passed 28
of 35 tests before the additional resolution-supervision test was added; seven existing
learning-rate schedule tests fail because the current `train.py` lacks `create_optimizer`.
That script was not modified. CUDA is unavailable here, so full-resolution GPU execution,
12 GB memory fit, and actual training speed still require testing on the training machine.

Results of training to 10 epochs (I got impatient, this is likely undertrained):

Epoch 7 (TE1, non-recurrent):
```
mIoU:     0.66938467
mIoU@0.5: 0.67432593
S-measure: 0.82191864
F-measure (adaptive/mean/max): 0.75891710 / 0.76885671 / 0.77624929
Weighted F-measure: 0.72530333
E-measure (adaptive/mean/max): 0.86211790 / 0.86142316 / 0.86492364
MAE:      0.06047046
HCE:      127.3
```

Epoch 7 (TE1, recurrent):
```
mIoU:     0.67607786
mIoU@0.5: 0.67679039
S-measure: 0.82149383
F-measure (adaptive/mean/max): 0.77263176 / 0.77358446 / 0.77755586
Weighted F-measure: 0.73001897
E-measure (adaptive/mean/max): 0.86494389 / 0.86246995 / 0.86506224
MAE:      0.05994458
HCE:      107.3
```

## Independent IS-Net evaluation entry point

Added `evaluate_isnet.py` using the ISNetDIS implementation directly from
`DIS/IS-Net/models/isnet.py` and the existing checkpoint at
`DIS/saved_models/IS-Net-DIS/isnet.pth`. Model loading uses a direct source-module import,
without modifying sys.path or importing upstream training/data-loader code. State dictionaries
are loaded strictly, including support for state_dict/model wrappers and ordinary distributed
or compiled checkpoint prefixes. The DIS submodule's source and checkpoint were not edited.

All evaluation settings belong to the new script: checkpoint, image resolution, dataset
paths and selection, skin slice, compilation, AMP, HCE, IoU threshold, and prediction
binarization. It reuses this project's filename-stem pairing, CUDA setup helper, metric
process pool, metric report layout, and timing pattern. As explicitly requested, images and
masks are read directly from their existing directories on demand; IS-Net's dataset cache
scheme and cache loader are not used.

Preprocessing follows the submodule's inference implementation: bilinear resize to 1024,
uint8 quantization, then RGB normalization with image/255 - 0.5. IS-Net already returns
probabilities, so no extra sigmoid is applied. The first side prediction is bilinearly
resized to the source dimensions and min/max normalized. Numerically constant maps produce
zeros rather than amplifying interpolation noise or dividing by zero. Default outputs are
continuous uint8 probability maps, as in upstream IS-Net; optional BINARIZE_PREDICTION
thresholds at 0.5. The README documents this difference from the current sparse evaluator's
binary predictions, which affects comparisons of their metrics.

Extended the reusable MetricProcessPool and metric_worker in `evaluate.py` with an optional
explicit IoU threshold, defaulting to 0.5 for existing callers. IS-Net passes its own IOU_AT
value into the workers, including spawned processes, instead of reading the base evaluator's
configuration. Reports omit sparse routing diagnostics because IS-Net has no tile router.

Validation: eight IS-Net tests and all 12 recurrent tests passed. Tests cover independent
settings, rectangular PIL/NumPy input dimensions, RGB normalization, continuous/binary and
constant outputs, direct pairing across DIS folds without cache creation, invalid-fold
rejection, explicit metric thresholds, checkpoint wrappers, and a CPU forward pass with
the actual submodule checkpoint. That checkpoint also completed a separate 1024-resolution
CPU inference. An end-to-end synthetic one-image smoke test exercised the real checkpoint,
all eight spawned metric workers including HCE, and a nondefault 0.8 IoU threshold.
These smoke-test scores are functional checks, not dataset accuracy measurements. Python
compilation and scoped whitespace checks passed. Full DIS accuracy and CUDA execution
were not tested in this session.

## Audit of IS-Net F-measure similarity after binarization

The user reverted the HCE-only experiment after confirming that turbo-hce and the original
DIS implementation differed only in displayed rounding. Audited the restored multi-metric
IS-Net evaluator, its shared metric worker, and canonical BiRefNet's current
`evaluation/metrics.py` fetched from the upstream repository. Structural AST comparisons
confirmed that local `_prepare_data`, `_get_adaptive_threshold`, `FMeasure`, and `EMeasure`
are identical to their canonical definitions. No changes were made to `metrics.py` or the
upstream metric implementation.

There is no F-measure field mixup in IS-Net evaluation. The worker returns adaptive F and
an image-averaged threshold curve; reporting independently reads adaptive, the curve mean,
and its maximum. Maximum is taken after averaging curves across images, matching canonical
BiRefNet, rather than averaging each image's maximum.

For nonconstant binary masks, 255 of the 256 histogram thresholds (255 down to 1) select
exactly the same foreground. The final threshold, 0, selects every pixel. Adaptive
threshold min(2 * mean(prediction), 1), using >=, also selects the original binary foreground.
Consequently, adaptive F equals maximum F whenever the binary-mask score is at least the
all-foreground endpoint. Mean F is (255 * F_binary + F_all_foreground) / 256, so it is
usually only slightly lower. This explains the observed fold results without a metric bug.
It is not a universal identity for every binary mask: the all-foreground endpoint can win,
and degenerate constant predictions have their own threshold behavior.

A synthetic fixture with 16 true positives, 4 false positives, and 4 false negatives among
100 pixels produced adaptive/mean/maximum F of 0.8 / 0.7978331368 / 0.8 in both the local
and freshly downloaded canonical implementations. The all-foreground endpoint was
0.2452830189, independently explaining the mean. A continuous fixture produced separated
adaptive/mean/maximum values of 0.8666666667 / 0.8917015080 / 0.9454545455, again identical
locally and upstream. These are synthetic audit checks, not model accuracy measurements.

IS-Net binarizes after bilinear resizing to source dimensions, so enabled binarization
returns only 0 and 255. The sparse evaluator instead binarizes before Lanczos resizing,
which can create gray edge pixels and leave a varying threshold curve. Neither pipeline
was changed, and the user's current IS-Net settings (binarization enabled, all DIS folds)
were preserved. README now explains this comparison limitation and the binary-mask curve.

Also identified an upstream edge case: an all-black prediction gets adaptive threshold
zero, and >= therefore labels every pixel foreground. Against a target with 20% foreground,
this produced adaptive/max F of 0.2452830189 and mean F of 0.0009581368. Left this behavior
unchanged as explicitly requested for issues in BiRefNet code.

Fixed one separate IS-Net reporting defect: formatting IOU_AT with one decimal place
could label an actual threshold of 0.75 as 0.8. Its label now preserves that threshold.
Replaced stale HCE-only tests left after the user's revert with regression tests for binary
and continuous inference-to-F-measure flow, worker result integrity, separate adaptive/mean/
maximum report fields, and the 0.75 IoU label. All ten IS-Net tests pass, including real
checkpoint CPU inference. Python compilation and scoped whitespace checks passed.

## Foreground/background CIELAB mean-color distance across DIS

Added `dis_color_distance.py` to measure Euclidean ΔE76 between each image's mean foreground
and background pixel colors in CIELAB. Inputs are treated as sRGB and converted with
scikit-image's rgb2lab using D65 white and the 2-degree observer. Pixels are converted to
Lab before region averaging, which differs from converting the mean RGB colors. Foreground
is mask >128 by default. Every native-resolution pixel is included; there is no resizing,
sampling, augmentation, or model inference. Split statistics give each valid image equal
weight, and overall evaluation pools the four test folds rather than averaging fold means.

The script directly reads filename-stem-paired images and masks, ignores non-image metadata,
and rejects duplicate or unmatched partners and dimension mismatches. Missing foreground
or background regions are explicitly counted and excluded rather than assigned zero distance.
CLI options configure the dataset root, output directory, worker count, row-chunk size,
mask threshold, and optional direct conversion. Source images are assumed sRGB; embedded
color profiles are not transformed separately.

Native-resolution direct conversion proved slow. The default builds a temporary 192 MiB
float32 table of the same Lab conversion for every possible 8-bit RGB color. Read-only
memory mappings share it between worker processes. Row chunks bound the temporary Lab
arrays, and float64 reductions compute region means. The temporary table is deleted after
the run. This accelerates conversion without changing source pixels or approximating their
colors. The final full dataset run used eight workers and 256-row chunks; script defaults
to four workers. The original dataset at /home/samuel/ai_data/DIS5K was analyzed, including
3,000 original training images rather than the statically augmented training copies.

Results (distances are ΔE76; standard deviations are population standard deviations):

```text
Split        Images   Mean        Median      Std
DIS-TR       3000     26.211185   24.609567   13.621972
DIS-VD        470     23.695694   21.687919   13.535735
DIS-TE1       500     21.400955   19.111610   12.510049
DIS-TE2       500     24.360802   22.557518   13.099086
DIS-TE3       500     24.684798   22.858623   13.571673
DIS-TE4       500     26.935111   24.668610   14.319618
DIS-TE-all   2000     24.345417   22.327985   13.535333
```

All 5,470 images had both regions; no images were excluded. Saved per-image region means,
pixel counts, distances, statuses, and source paths in
`analysis/dis_color_distance/per_image.csv`, and method metadata plus split statistics in
`analysis/dis_color_distance/summary.json`. README now documents invocation and interpretation.

The training split has greater average global mean-color separation than the pooled test
set, and separation increases from TE1 through TE4. Thus, these results do not show declining
global color contrast across the test fold sequence. This statistic cannot by itself explain
why color augmentation helps one architecture more than another: global region means can
hide local boundary contrast, texture, and multimodal color distributions. No model accuracy
measurements or augmented-image comparisons were added by this experiment.

## DIS validation evaluation flag

Added `DIS_VALIDATION: bool = False` to `evaluate.py`, `evaluate_isnet.py`, and
`evaluate_recurrent.py`. Set the flag in the script being run to evaluate image/mask pairs
from `/home/samuel/ai_data/DIS5K/DIS-VD/im` and `DIS-VD/gt`. IS-Net resolves this split
relative to its existing `DIS_DATA_DIR`. Validation selection takes precedence over skin
and DIS test-fold settings; disabled flags preserve existing dataset selection. The recurrent
script has its own validation flag while retaining baseline settings for its other datasets.

## IS-Net eager and compiled inference benchmark

Added `benchmark_isnet.py` in the project root, reusing the existing IS-Net checkpoint
loader and benchmark reporting helpers. Defaults are CUDA, both eager and torch.compile
execution, batch-one 1024x1024 FP32 inputs, all four DIS test folds, and ten warm-up passes.
The default checkpoint follows `evaluate_isnet.py`, currently its skin-trained checkpoint;
`--checkpoint` selects other weights explicitly. Optional settings select DIS validation,
the skin slice, a maximum image count, input size, warm-up count, one execution mode,
explicit CPU execution, or CUDA BF16 autocast.

Inputs follow IS-Net evaluation's bilinear resize, uint8 conversion, and subtraction of
0.5 after scaling to [0, 1]. Both execution modes use identical ordered inputs and precision.
Synchronized wall-clock timings cover the full forward pass, including Python dispatch,
and exclude decoding, preprocessing, transfers, and mask postprocessing. Compilation occurs
during separately reported warm-up. Reports include mean/median/p95 latency, throughput,
compiled speedup, device, PyTorch/CUDA versions, and TF32 settings. Models are released
between modes. README documents invocation and the model-only timing limitation.

Updated `benchmark.py` and `benchmark_isnet.py` to report peak CUDA memory allocated and
reserved by PyTorch, in MiB, for each eager/compiled mode. Shared result fields and helpers
record warm-up peaks (including lazy compilation) separately from measured-inference peaks.
Peak counters reset before warm-up and again before measured inference, with device
synchronization. Figures include resident model weights, inputs, outputs, and compiled graph
pools. Reserved memory during inference includes cache retained from warm-up. They exclude
other GPU processes, CUDA context memory, and allocations outside PyTorch's allocator.
CPU execution reports GPU memory as unavailable. README documents these limits.

The baseline benchmark now releases the warm-up input before measurement, releases each
input after its forward pass, and collects model references before clearing the CUDA cache
between modes, matching the IS-Net benchmark's cleanup behavior.

## MIT EfficientViT-B2 encoder comparison

Added `EncoderArchitecture` to the existing `ModelConfig`, retaining SwinV2-T as the default
and adding MIT Han Lab's ICCV 2023 EfficientViT-B2. The unchanged upstream B2 backbone
returns native stride-4/8/16/32 NCHW features with 48/96/192/384 channels. Four learned 1x1
adapters project to the existing decoder's 96/192/384/768 widths without resizing. Decoder,
sparse refinement, routing quota, auxiliary supervision, losses, input preprocessing,
augmentation, metrics, and training hyperparameters are unchanged.

The official ADE20K checkpoint in `pretrained_weights/efficientvit_seg_b2_ade20k.pt` contains
428 nested state-dictionary tensors. Strictly loaded 354 backbone keys and all 14,977,008
backbone parameters, explicitly ignoring 74 original segmentation-head keys. No missing,
unexpected, or shape-mismatched keys remain. Source is
`https://huggingface.co/han-cai/efficientvit-seg/resolve/main/efficientvit_seg_b2_ade20k.pt`;
SHA-256 is `fabfa7163e35d14888690969cd852069f399137be39697bfe5165f03ea76b510`.
The loader supports nested wrappers and common prefixes, validates the complete backbone,
reports incompatibilities, and refuses partial/random fallback. Configuration records the
selected architecture, local weight path, source, and checksum in new training checkpoints.
Old Swin configurations and state-dictionary names remain compatible.

The existing training schedule freezes/unfreezes corresponding B2 backbone stages. New
adapters always train in the existing encoder optimizer group; frozen B2 BatchNorm stages
retain pretrained statistics. Both training entry points use the same architecture setting.
Full-checkpoint restoration bypasses the original pretrained file and loads strictly.

Added shape, full-model output, full-resolution backward, staged-training, strict-loader,
architecture-mismatch, B2 checkpoint, and legacy Swin checkpoint checks. All five focused
tests passed on CPU, including 1024x1024 forward/backward and auxiliary outputs. Full-suite
learning-rate tests expose seven existing errors from absent `train.create_optimizer`;
the same seven errors were reproduced using the unchanged HEAD version of `train.py`.
The final full-suite run executed 62 tests, with 55 passing and those seven errors.
Encoder diagnostics use evaluation mode temporarily to avoid changing BatchNorm statistics.

Extended the existing FLOP profiler to select either encoder and count backbone and adapters
separately. At 1024, B2 model cost is 284.95 GFLOPs: backbone 64.078, adapters 2.416,
decoder 67.19, and sparse refinement 147.49 (192 of 1024 tiles). Detail/semantic/context
projections account for the remaining counted cost. B2 encoder parameters total 15,370,128,
including 393,120 adapter parameters; full model parameters total 16,683,313. The profiler
prints operators without counting formulas and retains its existing routing/gather/scatter
omission. Both encoder configurations were profiled successfully.

Added `benchmark_encoders.py` for identical encoder-only/full-model 1024 inference settings.
CUDA was unavailable, so GPU, AMP, compile, DDP, and ONNX execution remain unverified.
No training run or segmentation accuracy comparison was performed.

CPU timing on AMD Ryzen 7 4800H, four threads, batch-one 1024 FP32 eager inference, two
warm-ups, and five measured iterations: Swin encoder 2011.00 ms/full model 5813.26 ms;
B2 encoder 870.18 ms/full model 5229.54 ms. These short-run shared-CPU measurements do
not establish GPU performance. Swin's counted model cost is 407.94 GFLOPs, including
189.486 backbone GFLOPs; its decoder and sparse-refiner counts equal the B2 configuration.

Documented configuration, provenance, limitations, verification, and dependency/submodule
setup in `ENCODER_COMPARISON.md`, linked from README. The submodule uses import-only lazy
changes to avoid unrelated trainer/export/autoencoder/SAM and Triton dependencies; backbone
computations are unchanged. `efficientvit_imports.patch` preserves those changes for fresh
submodule checkouts. Explicitly listed NumPy, already installed, without installing/upgrading
packages or adding weight files. B2 loading also succeeded with Triton and onnxsim blocked.

Results (unaugmented):

Epoch 42 (TE1):
```
mIoU:     0.64813680
mIoU@0.5: 0.65243890
S-measure: 0.80864388
F-measure (adaptive/mean/max): 0.74673586 / 0.75363941 / 0.76022802
Weighted F-measure: 0.70803388
E-measure (adaptive/mean/max): 0.85317661 / 0.85041322 / 0.85368239
MAE:      0.06546620
HCE:      145.1
```

Stats:
```
epoch=042 train_final_bce=0.0188 train_final_iou=0.0545 train_final_ssim=0.2190 train_localized_bce=0.0750 train_localized_ssim=0.2230 train_refinement_loss=0.1865 train_final_global_loss=0.1008 train_final_loss=0.1941 train_refinement_region_fraction=0.2284 train_ssim_region_fraction=0.3018 train_gate64_mean=0.6441 train_gate128_mean=0.7916 train_gate256_mean=0.7954 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=042 eval_loss=3.2315 eval_iou=0.7328 eval_dice=0.8458 eval_gate64_mean=0.6151 eval_gate128_mean=0.7894 eval_gate256_mean=0.7863 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.6434, 0.2575, 0.0276)  128=(0.1793, 0.0271, 0.0002)  256=(0.2168, 0.0560, 0.0110)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.7038, 0.3025, 0.0366)  128=(0.2161, 0.0302, 0.0001)  256=(0.2532, 0.0744, 0.0140)
IoU32: 0.5946  IoU64: 0.6665  IoU128: 0.7038  IoU256: 0.7281  IoUfinal: 0.7328
Recovery 32->64: 0.3394  64->128: 0.2571  128->256: 0.1832  256->final: 0.0444
```

Epoch 59 (TE1):
```
mIoU:     0.63826063
mIoU@0.5: 0.64263312
S-measure: 0.80044532
F-measure (adaptive/mean/max): 0.73252085 / 0.74076263 / 0.74893285
Weighted F-measure: 0.69567987
E-measure (adaptive/mean/max): 0.84902639 / 0.84833940 / 0.85205076
MAE:      0.06762572
HCE:      140.5
```

Epoch 59 (TE1-4):
```
mIoU:     0.72004216
mIoU@0.5: 0.72570737
S-measure: 0.84194296
F-measure (adaptive/mean/max): 0.81178059 / 0.81472069 / 0.82371420
Weighted F-measure: 0.77916638
E-measure (adaptive/mean/max): 0.90048399 / 0.89762429 / 0.90176125
MAE:      0.05562063
HCE:      971.3
```

Stats:
```
epoch=059 train_final_bce=0.0154 train_final_iou=0.0469 train_final_ssim=0.2151 train_localized_bce=0.0621 train_localized_ssim=0.2119 train_refinement_loss=0.1681 train_final_global_loss=0.0927 train_final_loss=0.1767 train_refinement_region_fraction=0.2275 train_ssim_region_fraction=0.3031 train_gate64_mean=0.6930 train_gate128_mean=0.8633 train_gate256_mean=0.7928 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=059 eval_loss=3.2021 eval_iou=0.7384 eval_dice=0.8495 eval_gate64_mean=0.6303 eval_gate128_mean=0.8303 eval_gate256_mean=0.7742 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5325, 0.2121, 0.0230)  128=(0.0960, 0.0129, 0.0001)  256=(0.2031, 0.0527, 0.0133)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.6741, 0.2890, 0.0276)  128=(0.1543, 0.0231, 0.0001)  256=(0.2620, 0.0735, 0.0154)
IoU32: 0.6033  IoU64: 0.6732  IoU128: 0.7090  IoU256: 0.7333  IoUfinal: 0.7384
Recovery 32->64: 0.3241  64->128: 0.2592  128->256: 0.1921  256->final: 0.0515
```

## EfficientViT fork changes and local GPU inference

Committed and pushed the import-only changes directly to the user's EfficientViT fork at
`https://github.com/samhaswon/efficientvit`, commit
`de88ccf0f3ef33c5ebe397ec30d68ef3e1ad4cc6` on `master`. Preserved public model/layer exports
and added two fork regression tests for minimal backbone/segmentation imports and export
compatibility; both passed in the local virtual environment. The fork checkout now points to
the new commit; the parent project's staged submodule entry remains unchanged. Updated setup
documentation. Removed the temporary manual import patch because the
fork now includes the changes. Backbone computations and weights remain unchanged.

The local virtual environment exposes an NVIDIA GeForce GTX 1650 Ti with 3.63 GiB usable
VRAM outside the sandbox. The earlier CUDA-unavailable report was caused by sandbox GPU
visibility, including when invoking `.venv/bin/python` inside the sandbox.

Both pretrained encoders passed batch-one 1024 FP32 GPU inference with expected encoder,
prediction, side-output, and semantic-gate shapes, all outputs finite, and the unchanged
192-tile routing quota. Mean synchronized GPU encoder/full-model latency, three warm-ups
and ten measured iterations: Swin 197.60/709.04 ms; B2 85.60/600.00 ms. Settings were
identical: eager FP32, batch one, 1024 input, four CPU threads, matmul TF32 disabled, cuDNN
TF32 enabled. Encoder timing includes the B2 feature adapters. Decoder/adapters were fresh
random weights; these figures do not compare trained segmentation accuracy.

Separate output-validation forwards recorded peak PyTorch-allocated VRAM of 1212.05 MiB
for Swin and 1165.94 MiB for B2. These include weights/input/forward temporaries, exclude
CUDA context, reserved allocator memory and other processes, and do not establish training
memory requirements. No GPU training, AMP, compiled inference, DDP, or ONNX checks were run.

## EfficientViT static signed INT8 experiment

Added `onnx_perf/quantize_static.py` for post-training static QDQ quantization, separate
from the existing ten-image QAT experiment. Uses the current EfficientViT-B2 epoch-59
checkpoint, signed symmetric INT8 activations, signed symmetric per-channel INT8 weights,
and Conv/MatMul/Gemm quantization. Calibration draws 64 DIS-TR images without replacement
using seed 42; evaluation uses all 500 DIS-TE1 images with the project's original PyTorch
bilinear preprocessing, zero-logit mask threshold, Lanczos resizing, and metric workers.
Stopped the partial FP32 accuracy run at the user's request and use their supplied epoch-59
PyTorch TE1 metrics as the baseline. Accuracy evaluation now defaults to QInt8 only;
FP32 latency benchmarks remain included for the speed comparison.

Found that the default ONNXScript export optimization drops EfficientViT's `1e-15`
attention denominator epsilon, yielding all-NaN FP32 predictions despite finite PyTorch
outputs. Disabled that exporter optimization and validated the preserved-epsilon graph
against PyTorch. Lowered nonoverlapping Col2Im to exact reshape/transpose operations.
CUDA calibration exceeded the GTX 1650 Ti's available VRAM; switched calibration to CPU.
Inference benchmarks still target CPU and CUDA in the project virtual environment, with
provider placement profiling to distinguish GPU work from CPU fallback.

Runtime artifacts and raw results are saved under
`onnx_perf/runtime_results/efficientvit_static_int8/`. The final FP32 ONNX equivalence
check on the first real TE1 image has maximum absolute logit error 0.0005865, mean error
0.0000296, and two differing binary pixels out of 1,048,576. ORT basic preprocessing folds
batch normalization; the FP32 artifact is 71,118,373 bytes and QInt8 is 22,751,690 bytes
(68.0% smaller). Verified that all 385 activation zero points are INT8 and zero.

ONNX Runtime 1.29.0's QDQ propagation optimizer creates a QuantizeLinear node with
conflicting signed output and unsigned zero-point types. Disable only
`QDQPropagationTransformer` in inference sessions. The calibrator's intermediate-output
cap discards collected ranges before merging them; avoid that cap. Two regression tests
pass, covering the attention epsilon and retention of extremes across calibration samples.

Mean full-model host-input/host-output runtime latency, four CPU threads, batch one,
1024 input, five warm-ups, and 30 timed forwards over five real TE1 images: CPU FP32
2375.64 ms versus QInt8 3513.26 ms; CUDA FP32 475.10 ms versus QInt8 708.05 ms. QInt8
is about 48% slower on CPU and 49% slower on CUDA. CPU profiling records 107 QLinearConv,
12 QLinearMatMul, and two QGemm kernels, alongside floating-point operations. CUDA profiling
shows floating-point Conv/MatMul/Gemm kernels plus QDQ overhead, 192 CPU dequantizations,
and 192 host-to-device copies. This CUDA EP measurement does not demonstrate native
GPU INT8 arithmetic. No TensorRT engine was tested. Calibration and accuracy jobs were
stopped before timing. Hardware: Ryzen 7 4800H and GTX 1650 Ti, project virtual environment.
Detailed methods and results are in `onnx_perf/STATIC_INT8_REPORT.md`.

Full CUDA QInt8 TE1 evaluation, all 500 images, produced mIoU 0.02282889,
mIoU@0.5 0.02282319, S-measure 0.40257447, weighted F-measure 0.02777638,
MAE 0.20861081, and HCE 206.668. All predictions were finite. This severely degrades
the supplied FP32 baseline (mIoU 0.63826063, S-measure 0.80044532, MAE 0.06762572).
A three-image backend cross-check found CPU/CUDA mask disagreement of 3.27%, 24.07%,
and 22.16%, so the CUDA score cannot be assumed to describe native CPU INT8 accuracy.
Started full CPU TE1 evaluation to resolve that distinction, then stopped it at the user's
request because inference speed was the main priority. No CPU aggregate accuracy is
reported. Accuracy files now include the execution provider in their names so results
from the two backends do not overwrite each other. Recorded this configuration as a
relative failure: smaller artifact, slower CPU/CUDA inference, and collapsed CUDA TE1
accuracy. Preserved the signed INT8 model, calibration cache, raw timings, profiles,
backend cross-check, and complete CUDA accuracy metrics for a possible future revisit.
No further quantization tuning is being pursued.

## EfficientViT FP32 and QInt8 TensorRT benchmarks

Added `onnx_perf/benchmark_static_trt.py` to benchmark the preserved FP32 and static QInt8
ONNX artifacts through TensorRT EP in the project virtual environment. Uses the same
batch-one 1024 inputs, first five real TE1 images, four CPU threads, five warm-ups, 30
timed forwards, and host-input/host-output timing convention as the previous experiment.
FP16 is disabled. QInt8 uses the existing explicit QDQ calibration scales, without a new
calibration table or retraining. Engine building is excluded from steady-state timing.
Profiles record TensorRT/CUDA/CPU placement; engine caches and inspector output are kept
with the existing runtime artifacts.

TensorRT 10.16.1.11 through ONNX Runtime 1.29.0 on GTX 1650 Ti: FP32 mean/median
248.1777/248.1267 ms (4.029 images/s), QInt8 204.3999/204.0589 ms (4.892 images/s).
QInt8 has 17.64% lower latency and 1.214x throughput versus TensorRT FP32. TensorRT is
1.914x faster than the previous CUDA EP FP32 run and 3.464x faster than CUDA EP QInt8.
First-time session setup/build took 308.24/325.10 seconds, excluded from timing.
Each model's compute graph runs in one TensorRT engine. FP32 has no fallback nodes;
QInt8 retains 192 CPU weight dequantizations and 192 host-to-device copies, included in
timing, with no compute partition falling back to CUDA EP. Captured CUDA kernel traces
confirm native INT8 convolution kernels in the QInt8 engine, alongside floating-point
operations. Engine inspector metadata exposes layer names only, so kernel traces provide
the precision evidence. Serialized engine sizes are FP32 73,363,644 bytes and QInt8
26,240,820 bytes.

Both checked outputs were finite. The single-image FP32 TensorRT/CUDA EP comparison has
maximum/mean absolute logit error 0.0021820/0.0000789 and three differing binary pixels
out of 1,048,576. QInt8 TensorRT/CUDA EP masks differ by 3.53% on that image; the prior
CUDA EP TE1 accuracy therefore does not establish TensorRT accuracy. No full TE1 accuracy
evaluation or quantization tuning was performed in this extension. The performance
conclusion improves with TensorRT, while TensorRT accuracy remains unmeasured.

Added these results to `onnx_perf/STATIC_INT8_REPORT.md` and retained raw timing samples,
ORT placement profiles, cached engines, CUDA kernel traces, and build/verification logs
under `onnx_perf/runtime_results/efficientvit_static_int8/`.


## SwinV2-T prev_8_augmented decoder analysis

Evaluated epoch-25 `checkpoints/prev_8_augmented/best.pt` with strict SwinV2-T loading,
project virtual environment CUDA, FP32 eager batch-one inference at 1024. No model,
training, evaluation, or checkpoint changes. Saved full report, plots, intervention CSV,
and raw measurements under `analysis/prev_8_augmented_decoder/`.

All 470 DIS-VD images: mean per-image IoU 0.734977, boundary F 0.796690,
thin-recall proxy 0.559447, probability MAE 0.053257. Sparse refinement adds 0.003857
IoU, but worsens IoU on 129 images. Saved checkpoint IoU 0.755992 uses a different global
pixel aggregate. Also sampled 16 images per test fold; no new full native-resolution HCE.

Ran 34 paired interventions plus baseline on 32 validation images, activation/weight spectra,
eight-image gradient and attention diagnostics, all-tile repairability oracles, and
CUDA cost profiling. Full model counts 407.94 GFLOPs; refiner counts 147.49 (36.2%)
and takes about 299 of 698 ms measured forward time. Last dense blocks, Swin lateral
connections, native-detail input, and the finest semantic inheritance gate matter.
Low covariance rank does not establish disposable channels; gradients remain distributed.

Router covers 49.3% of coarse errors versus error-tile oracle coverage 94.7% at 192 tiles.
Uncertainty-only routing adds 0.001392 IoU on the diagnostic subset. The eight-image
net-utility oracle adds 0.014477 IoU over learned selection with unchanged weights/quota;
17.5% of selected tiles have negative correction utility. Oracle labels are diagnostic.

Full 470-image verification rejected hard suppression of low-energy 64-stage channels:
mean IoU rises only 0.001761 with an interval crossing zero, thin recall falls 0.007001,
and worst-image IoU falls 0.157460. This overturns its initially promising 32-image result.

Changing refiner dilations 2/2/3 to 1/1/1 reduced matched CUDA forward time from
696.85 to 628.48 ms (9.81%) without changing parameter count or counted FLOPs. The
32-image diagnostic subset lost 0.000373 IoU and 0.003663 thin recall without fine-tuning.
Direct dilation experiments and timings are in the report and `raw/dilation.json`.
Prioritize utility-aware routing and safe correction supervision,
fine-tuned efficient spatial mixing, a modest semantic-conditioned detail-stem extension,
and tested refiner compression. Preserve thin-structure quality when judging compute savings.

## Original global bottleneck attention after SwinV2 integration

Checked Git history, current modules, and the prev_8_augmented checkpoint. Integration
commit `a4e326d` removed the scratch encoder's 32x32 full-attention stage along with
`HierarchicalAttentionEncoder`, `EncoderStage`, and `AttentionBlock`. Before integration,
`window_sizes=(8, 8, 8, 0)` enabled full attention over all 1,024 tokens at that stage.
Retaining the decoder did not preserve this encoder-side module.

Current SwinV2-T final-stage blocks use 8x8 windows with shifts 0 and 4. The decoder seed
is a 768-to-112 pointwise projection and GELU with no additional attention. Checkpoint
attention outside the encoder is limited to the pooled per-tile refiner module.
Updated the decoder report with this distinction and a possible full-attention restoration
experiment at width 112, estimated 0.573 GFLOPs for attention and its projections.
No runtime or accuracy improvement is established, and no source code or weights changed.

## Restored full attention at the decoder bottleneck

Restored one full-attention and expansion-four MLP block after the decoder seed projection,
before `head32`. At 1024 input it covers all 1,024 positions at 32x32, with width 112 and
four heads. Uses pre-normalization and the original `1e-4` attention/MLP residual scales.
New ModelConfig instances enable one block; old checkpoint configurations missing the new
field normalize to zero and retain strict loading. Resuming an old checkpoint therefore
retains its architecture; attention fine-tuning requires explicit upgrade and a fresh optimizer.
Preserved the existing user edit selecting SwinV2-T in `train.py`.

Added a standalone CUDA profiling script and bottleneck rows/options in `flops.py`.
Compared the epoch-25 checkpoint with/without newly initialized attention using shared
weights, five real DIS-TE1 inputs, five warm-ups per mode, and 30 forwards per mode in
alternating AB/BA order. Project virtual environment, GTX 1650 Ti, FP32 eager, batch one,
1024 input, GPU-resident input. No model training or checkpoint rewriting was performed.

Parameters rise from 28,894,219 to 29,046,427 (+152,208, 0.53%). Counted FLOPs rise from
407.9406 to 408.7186 GFLOPs (+0.7780, 0.19%). Attention/projections cost 0.5725 GFLOPs
and the MLP 0.2055. Full-forward CUDA mean is 695.660 ms baseline and 696.518 ms restored
(+0.859 ms, 0.12%); paired-difference standard deviation is 2.119 ms. Isolated block
mean is 1.053 ms over 100 forwards. Steady allocated/reserved peaks match at 1260.632/
1986.000 MiB in the shared-weight comparison, which keeps new weights resident in both
modes; new FP32 parameter storage adds 0.581 MiB to the original architecture.

All sampled logits and CUDA block gradients were finite. Four new connectivity, gradient,
placement, and legacy compatibility tests pass. Complete suite: 59 passes and seven
pre-existing LR-schedule errors due to missing `train.create_optimizer`; unrelated training
APIs were not changed. Saved raw timings and detailed methods/limitations in
`analysis/prev_8_augmented_decoder/bottleneck_profile.json` and
`analysis/prev_8_augmented_decoder/BOTTLENECK_ATTENTION_PROFILE.md`. Accuracy gains remain
unmeasured because the restored block is untrained.


Results:

Epoch 54 (TE1):
```
mIoU:     0.67646631
mIoU@0.5: 0.68139951
S-measure: 0.82404867
F-measure (adaptive/mean/max): 0.75964163 / 0.76993792 / 0.77731162
Weighted F-measure: 0.72919771
E-measure (adaptive/mean/max): 0.86218033 / 0.86125855 / 0.86475934
MAE:      0.06142089
HCE:      138.6
```

Epoch 54 (TE1-4):
```
mIoU:     0.74771945
mIoU@0.5: 0.75383927
S-measure: 0.85962337
F-measure (adaptive/mean/max): 0.83343718 / 0.83663850 / 0.84482216
Weighted F-measure: 0.80453813
E-measure (adaptive/mean/max): 0.91132753 / 0.90822950 / 0.91257421
MAE:      0.05035186
HCE:      979.5
```

Stats:
```
epoch=054 train_final_bce=0.0214 train_final_iou=0.0577 train_final_ssim=0.2198 train_localized_bce=0.0841 train_localized_ssim=0.2244 train_refinement_loss=0.1963 train_final_global_loss=0.1052 train_final_loss=0.2033 train_refinement_region_fraction=0.2294 train_ssim_region_fraction=0.3037 train_gate64_mean=0.7035 train_gate128_mean=0.8063 train_gate256_mean=0.7900 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=054 eval_loss=2.3766 eval_iou=0.7653 eval_dice=0.8670 eval_gate64_mean=0.6806 eval_gate128_mean=0.7819 eval_gate256_mean=0.7700 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4474, 0.2142, 0.0132)  128=(0.1912, 0.0488, 0.0014)  256=(0.2451, 0.0578, 0.0206)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4980, 0.2341, 0.0207)  128=(0.2615, 0.0759, 0.0017)  256=(0.2652, 0.0849, 0.0291)
IoU32: 0.6208  IoU64: 0.6898  IoU128: 0.7295  IoU256: 0.7605  IoUfinal: 0.7653
Recovery 32->64: 0.3571  64->128: 0.3096  128->256: 0.2431  256->final: 0.0501
```

Epoch 75 (TE1):
```
mIoU:     0.68068302
mIoU@0.5: 0.68563217
S-measure: 0.82446228
F-measure (adaptive/mean/max): 0.76154887 / 0.77163422 / 0.77915161
Weighted F-measure: 0.73190873
E-measure (adaptive/mean/max): 0.86376794 / 0.86362743 / 0.86735980
MAE:      0.06072350
HCE:      134.5
```

Epoch 75 (TE4):
```
mIoU:     0.76631434
mIoU@0.5: 0.77556445
S-measure: 0.86938677
F-measure (adaptive/mean/max): 0.86029368 / 0.86006069 / 0.87055446
Weighted F-measure: 0.83350130
E-measure (adaptive/mean/max): 0.93302674 / 0.92749937 / 0.93369190
MAE:      0.04835426
HCE:      2693.8
```

Epoch 75 (TE1-4):
```
mIoU:     0.74951330
mIoU@0.5: 0.75582988
S-measure: 0.85951595
F-measure (adaptive/mean/max): 0.83242713 / 0.83568135 / 0.84405479
Weighted F-measure: 0.80438729
E-measure (adaptive/mean/max): 0.91131007 / 0.90809463 / 0.91249188
MAE:      0.05057505
HCE:      944.0
```

Stats:
```
epoch=075 train_final_bce=0.0184 train_final_iou=0.0512 train_final_ssim=0.2167 train_localized_bce=0.0726 train_localized_ssim=0.2158 train_refinement_loss=0.1805 train_final_global_loss=0.0982 train_final_loss=0.1884 train_refinement_region_fraction=0.2293 train_ssim_region_fraction=0.3044 train_gate64_mean=0.7179 train_gate128_mean=0.8496 train_gate256_mean=0.7788 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=075 eval_loss=2.3489 eval_iou=0.7663 eval_dice=0.8677 eval_gate64_mean=0.7051 eval_gate128_mean=0.8166 eval_gate256_mean=0.7340 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4147, 0.2088, 0.0109)  128=(0.1397, 0.0418, 0.0017)  256=(0.2276, 0.0566, 0.0228)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4524, 0.2276, 0.0103)  128=(0.2210, 0.0699, 0.0023)  256=(0.3275, 0.1044, 0.0401)
IoU32: 0.6241  IoU64: 0.6931  IoU128: 0.7285  IoU256: 0.7619  IoUfinal: 0.7663
Recovery 32->64: 0.3493  64->128: 0.3048  128->256: 0.2499  256->final: 0.0533
```

Epoch 95 (TE1):
```
mIoU:     0.68231684
mIoU@0.5: 0.68730127
S-measure: 0.82543128
F-measure (adaptive/mean/max): 0.76268675 / 0.77239806 / 0.77950263
Weighted F-measure: 0.73303849
E-measure (adaptive/mean/max): 0.86298488 / 0.86244235 / 0.86613367
MAE:      0.05989767
HCE:      137.4
```

Epoch 95 (TE4):
```
mIoU:     0.76122318
mIoU@0.5: 0.77049824
S-measure: 0.86645728
F-measure (adaptive/mean/max): 0.85809725 / 0.85770988 / 0.86772960
Weighted F-measure: 0.83008683
E-measure (adaptive/mean/max): 0.92916267 / 0.92343531 / 0.92993132
MAE:      0.05011207
HCE:      2721.8
```

Epoch 95 (TE1-4):
```
mIoU:     0.74814366
mIoU@0.5: 0.75449672
S-measure: 0.85920479
F-measure (adaptive/mean/max): 0.83246110 / 0.83533401 / 0.84325117
Weighted F-measure: 0.80368967
E-measure (adaptive/mean/max): 0.90965946 / 0.90649322 / 0.91096619
MAE:      0.05077055
HCE:      952.8
```

Stats:
```
epoch=095 train_final_bce=0.0163 train_final_iou=0.0464 train_final_ssim=0.2145 train_localized_bce=0.0641 train_localized_ssim=0.2089 train_refinement_loss=0.1685 train_final_global_loss=0.0931 train_final_loss=0.1774 train_refinement_region_fraction=0.2293 train_ssim_region_fraction=0.3064 train_gate64_mean=0.7183 train_gate128_mean=0.8773 train_gate256_mean=0.7617 semantic_selected_tiles=192.0 final_selected_tiles=192.0
epoch=095 eval_loss=2.4758 eval_iou=0.7686 eval_dice=0.8691 eval_gate64_mean=0.7002 eval_gate128_mean=0.8404 eval_gate256_mean=0.7179 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4051, 0.2123, 0.0148)  128=(0.1191, 0.0380, 0.0016)  256=(0.2618, 0.0579, 0.0243)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4505, 0.2577, 0.0179)  128=(0.1935, 0.0633, 0.0025)  256=(0.3798, 0.1008, 0.0408)
IoU32: 0.6316  IoU64: 0.6965  IoU128: 0.7333  IoU256: 0.7642  IoUfinal: 0.7686
Recovery 32->64: 0.3417  64->128: 0.2914  128->256: 0.2370  256->final: 0.0487
```

## Full validation inference-only routing and correction acceptance

Evaluated the latest epoch-95 SwinV2-T checkpoint, `checkpoints/best.pt`, with its trained
restored 32x32 global bottleneck attention on all 470 DIS-VD images. Used FP32 eager CUDA,
eval mode, `torch.inference_mode()`, identical 1024-square preprocessing, and exactly 192
32x32 tiles per image. Cached dense features across routing variants. Architecture, weights,
training, losses, and production routing defaults were unchanged; checkpoint and protected
source hashes matched before and after inference. Cached baseline exactly matched a normal
full forward on the first image.

Tested router logit minus lambda times mean absolute coarse logit for lambda 0, 0.25, 0.5,
1, and 2, plus uncertainty-only routing. Baseline mean per-image IoU was 0.750356, probability
MAE 0.053571, boundary F 0.798807, and thin recall 0.542053. Lower lambda values worsened all
four metrics. Lambda 2 and uncertainty-only slightly improved aggregate quality, but their
paired IoU changes, +0.000343 and +0.000549, had 95% bootstrap intervals crossing zero.
Uncertainty-only replaced 87.14 of 192 baseline tiles on average, improved MAE, boundary F,
and thin recall with intervals excluding zero, but worsened IoU on 190 images.

Both ground-truth acceptance oracles reused the already computed baseline corrections.
Strict per-tile binary-error acceptance raised IoU to 0.754542, a paired +0.004186
[0.003525, 0.004985], with IoU improvement on all 470 images. It rejected 65.35% of tiles,
including ties; only 21.97% of baseline tiles strictly increased binary errors, while 43.37%
were binary-neutral. Normal refinement fixed 1,095,920 pixels and broke 791,004, versus
923,469 fixed and 333,994 broken under binary acceptance. This removes 284,559 net errors
relative to normal refinement. BCE acceptance reached IoU 0.752760, rejected 59.45%, fixed
706,140 pixels and broke 253,153, but reduced thin recall to 0.535850. Both oracle results
are unattainable at inference without ground truth. Acceptance has greater measured
potential than score calibration, but this does not establish an achievable learned gate.

Saved standalone diagnostic and audit scripts, per-image metrics, all 90,240 baseline tile
decisions, paired 4,000-resample bootstrap intervals, metadata, manifest, and comparison report
under `analysis/routing_acceptance/`. Five filename-ordered 94-image groups support the
full-set interpretation. Audited exact tile counts, acceptance criteria, fixed/broken sums,
and nonincreasing oracle target errors/BCE. Boundary F uses a two-pixel Chebyshev tolerance;
thin recall covers foreground with less than half foreground in a 9x9 neighborhood. Metrics
are on the model grid, not native-resolution HCE. Validation calibration is not an independent
test-set result, and intervals are unadjusted for multiple comparisons.

### Quality versus K

Ran the same epoch-95 checkpoint on all 470 DIS-VD images with baseline semantic/uncertainty
routing and K=(0, 48, 96, 192, 384, 1024). Kept architecture, weights, preprocessing,
training code, losses, and production defaults unchanged. Reused independent tile corrections
computed in chunks of at most 192 patches, with no ground-truth acceptance. K=0 is the dense
prediction; K=1024 refines all tiles. This measures quality versus tile work, not latency.

| K | Mean per-image IoU | Probability MAE | Boundary F | Thin recall |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.746171 | 0.054610 | 0.790548 | 0.516294 |
| 48 | 0.747422 | 0.054350 | 0.794022 | 0.521796 |
| 96 | 0.748677 | 0.054059 | 0.796233 | 0.529496 |
| 192 | 0.750356 | 0.053571 | 0.798807 | 0.542053 |
| 384 | 0.751630 | 0.053027 | 0.801044 | 0.557619 |
| 1024 | 0.752237 | 0.052782 | 0.801549 | 0.562079 |

Quality improves monotonically in aggregate, with diminishing returns. Relative to K=192,
K=384 gains 0.001274 IoU (95% paired bootstrap interval [0.000583, 0.001955]) at twice the
tile work. K=1024 gains 0.001881 [0.001089, 0.002690] at 5.33 times the tile work. K=384
captures approximately 90% of the dense-to-all-tile IoU gain using 37.5% of tiles; the last
640 tiles add 0.000607 IoU. All four paired metric intervals favor K=384 and K=1024 over
192. Smaller budgets worsen all four metrics. Improvements are not universal: K=384 worsens
IoU on 142 images, and K=1024 on 138. No deployment K was changed or latency optimum claimed.
The earlier K=192 binary oracle's 0.004186 IoU gain remains larger than the gain from
refining every tile, supporting correction quality as a limitation.

Saved PNG/SVG curves, per-image results, 4,000-resample paired bootstrap comparisons, and
metadata under `analysis/tile_budget/`, with runner `analysis/tile_budget_curve.py`.
Direct K=48 and normal K=192 checks matched cached corrections exactly on the checked image.
Cross-run K=192 maximum per-image numerical drift was 0.00000341 IoU, 0.000000015 MAE,
0.00004333 boundary F, and zero thin recall. Recorded this CUDA variation rather than
requiring bitwise equality across runs; checkpoint and protected-source hashes matched.

### Actual correction utility by routing rank

Extended the same epoch-95 checkpoint diagnostic to all 481,280 tiles across all 470 DIS-VD
images. Previous runs saved metrics rather than all-tile logits, so recomputed the unchanged
refiner in 192-patch chunks and cached per-tile scores, fixed/broken pixels, thin-foreground
recoveries/losses, and dense errors. Used the same inference-only preprocessing and baseline
routing score. Production architecture, routing, weights, training, and losses were untouched.

Utility is fixed minus broken binary pixels relative to the dense prediction. Positive utility
is the sum of positive tile net utilities. Pooled tile statistics by descending routing rank:

| Ranks | Mean net pixels/tile | Median | Beneficial / neutral / harmful | Positive utility share |
| --- | ---: | ---: | --- | ---: |
| 1-48 | 3.514 | 0 | 26.76% / 56.99% / 16.25% | 11.37% |
| 49-96 | 3.774 | 0 | 38.29% / 37.71% / 24.00% | 13.47% |
| 97-192 | 3.114 | 0 | 36.78% / 39.40% / 23.82% | 24.56% |
| 193-384 | 1.396 | 0 | 25.54% / 56.98% / 17.48% | 34.98% |
| 385-1024 | 0.237 | 0 | 3.42% / 94.13% / 2.45% | 15.61% |

All five mean-net-utility image-bootstrap intervals exclude zero. Top 192 captures 49.41%
of pooled positive utility (95% interval 46.13%-52.77%), versus a 57.55% mean of image-level
capture fractions. These have different image weightings. Precision@48/96/192/384/1024 is
26.76%/32.52%/34.65%/30.10%/13.42%. Within-image Spearman score versus signed utility averages
0.1099 [0.0997, 0.1207], compared with 0.5249 for utility magnitude; pooled signed rho is
0.1234. The score identifies correction magnitude much better than whether a correction helps.

Cumulative net/positive utility at K=192 is 648.8/1254.2 pixels per image, increasing to
1068.8/2538.5 at K=1024. Harmful tiles cancel 57.9% of all positive utility. Late tiles are
mostly low-yield but still contain useful corrections. Globally, 76.56% of tiles make no
binary changes and another 1.09% have balanced fixes/breaks. Thin net recovery increases
from 183.8 pixels/image at K=192 to 354.4 with all tiles; per-range recovery/loss counts and
all 1024 cumulative K values are saved in the report and CSV files.

Ground-truth upper bounds relative to baseline K=192: ranking the best 192 true-utility tiles
adds 1808.5 net corrected pixels/image [1654.7, 1986.8], acceptance at K=192 adds 605.4
[549.0, 664.4], and choosing the best existing-score prefix per image adds 960.9
[810.3, 1133.8] while using mean K=304.7 (median 306). Ranking exceeds acceptance by a paired
1203.0 pixels/image [1059.5, 1370.1] at the same tile budget. Better utility ranking therefore
has the largest measured ceiling; acceptance is complementary, and dynamic K alone cannot
filter harmful tiles within a selected prefix. All oracles require ground truth and are
unattainable inference policies. Even the ranking oracle removes only about 3.34% of remaining
baseline binary errors, and its attainable learned performance is unknown.

Saved the concise report, PNG/SVG plots, per-image range/cumulative/oracle CSVs, compact caches,
and 4000-resample paired image-cluster intervals in `analysis/rank_utility/`. Added standalone
inference/cache and analysis scripts, with cached-only reanalysis. A hand-calculated fixture
validated utility labels, precision, pooled versus image shares, and oracle comparisons.
Audited count bounds and positive-minus-negative identities. Prior quality-curve fixed/broken
counts differ by at most one pixel per image; thin counts agree to floating-point rounding.
No cutoff tie changes occurred. Checkpoint and protected-source hashes matched before/after.

### Joint utility-aware router supervision

Implemented the routing experiment in single-process and DDP full-model training without new
model parameters, architectural modules, or changes to the refiner, segmentation objectives,
optimizer, learning rates, or encoder stage-freeze rules. Defaults are utility start epoch 10,
full epoch 20, and 32 exploration tiles. Zero-based epochs 0-10 retain the exact boundary-router
BCE objective, epoch 15 uses a 50/50 mixture, and epoch 20 onward uses utility ranking alone.
The overall router-loss weight remains 0.25; inactive utility loss is logged without gradients.

Utility targets are detached binary fixed-minus-broken pixel counts divided by tile area,
using globally bilinearly upsampled dense logits as the reference. Pairwise logistic ranking
uses absolute utility-gap weights and separately normalized positive/harmful, positive/neutral,
neutral/harmful, within-positive, and within-negative comparisons. Equal-utility pairs,
including neutral/neutral pairs, are omitted. Train the actual combined routing score while
detaching only its coarse-confidence term and all correction labels. Router gradients may
still train shared features, while normal segmentation losses continue training the dense
cascade, gates, encoder stages allowed by the schedule, and selected-tile refiner.

Joint-training entry points no longer apply the previous ground-truth boundary-selection
bonus; normal predictions use the existing score-based top 192. This preserves inference
selection, but intentionally changes the earlier teacher-forced training selection. Warmup
preserves the old boundary loss formula, not the entire old training trajectory. Once alpha
is positive, sample 32 additional distinct tiles, eight from each equal outside-rank stratum,
and run only those patches through the existing refiner under no_grad on detached cached
features. No selected patch is recomputed for exploration. Exploratory logits never enter
final predictions or existing segmentation losses. Exploration remains active after epoch 20.

Added schedule-aware boundary/utility loss logging, score and utility means, valid-image
within-image Spearman aggregation, selected beneficial/neutral/harmful fractions, fixed/broken
and net pixels, observed-candidate positive capture, and stratum counts. These are sampled
candidate diagnostics, not all-tile oracle measurements or unbiased full-population capture.
Validation evaluates selected tiles only, without exploration; its capture is trivially one
when selected positive utility exists. CSV columns remain stable across the transition.

Checkpoints save routing settings separately from ModelConfig; resume restores them and uses
the absolute checkpoint epoch. Legacy checkpoints use current constants and their saved epoch,
so epoch-95 resume starts utility-only at epoch 96 with default settings. Existing evaluation
loaders ignore the new metadata and keep default inference unchanged. The recurrent frozen-base
trainer keeps its separate objective. Corrected the DDP constructor's pre-existing unsupported
forward_sync_buffers keyword to broadcast_buffers, without changing optimizer behavior.

Verification: 70 regression tests pass, including 11 new utility tests. All 16 focused utility,
loss, and logging tests pass after the final changes. Seven existing LR tests fail because
train.create_optimizer is absent; all seven failures were reproduced against the untouched
committed trainer. Those tests and LR behavior were left unchanged. Two CPU DDP processes
completed optimizer steps through epochs 0, 15, and 20. BF16 backward and fullgraph compile
capture with the eager backend passed on small test pyramids. A native 1024-grid test verifies
192 unique 32x32 prediction tiles, 32 disjoint detached exploratory tiles, unchanged final
logits even with extreme exploratory corrections, and finite segmentation gradients.

The real epoch-95 checkpoint strictly loads with identical parameter keys. Native 1024-square
logits, coarse logits, router logits, and selected indices exactly match pre-change commit
c44720853d7e2febc5fe1d31215066766d5dc4a1. A real-checkpoint joint backward at 256 resolution
(12 normal tiles plus 32 exploratory tiles, FP32, epoch-15 stage freezing) is finite with
nonzero encoder/decoder/router/refiner gradients. This reduced-size backward is not a native
1024 full-Swin backward benchmark; the native-grid backward test uses a small test encoder
and widths. Saved measured evidence in analysis/utility_routing_sanity.json. No full training
run, full-resolution GPU training benchmark, or multi-GPU CUDA run was launched, and the
epoch-95 checkpoint file is unchanged.

Results:

Epoch 41 (TE1):
```
mIoU:     0.66804232
mIoU@0.5: 0.67246401
S-measure: 0.81827020
F-measure (adaptive/mean/max): 0.75501631 / 0.76345254 / 0.76997029
Weighted F-measure: 0.72193497
E-measure (adaptive/mean/max): 0.86168968 / 0.86094111 / 0.86445856
MAE:      0.06146473
HCE:      162.3
```

Stats:
```
epoch=041 train_final_bce=0.0302 train_final_iou=0.0782 train_final_ssim=0.2293 train_localized_bce=0.1060 train_localized_ssim=0.2522 train_refinement_loss=0.2321 train_final_global_loss=0.1267 train_final_loss=0.2427 train_refinement_region_fraction=0.2464 train_ssim_region_fraction=0.3935 train_gate64_mean=0.6874 train_gate128_mean=0.8413 train_gate256_mean=0.4273 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Router alpha=1.000 boundary=5.2731 utility=0.6255 sampled_rho=0.1746 exploration=32.0 sampled_positive_capture=0.8382
epoch=041 eval_loss=2.1256 eval_iou=0.7592 eval_dice=0.8631 eval_gate64_mean=0.6950 eval_gate128_mean=0.8358 eval_gate256_mean=0.3888 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5809, 0.1086, 0.0074)  128=(0.1783, 0.0227, 0.0002)  256=(0.9976, 0.7645, 0.0501)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5430, 0.1120, 0.0079)  128=(0.2090, 0.0192, 0.0001)  256=(0.9965, 0.8465, 0.0896)
IoU32: 0.6174  IoU64: 0.6850  IoU128: 0.7219  IoU256: 0.7528  IoUfinal: 0.7592
Recovery 32->64: 0.3730  64->128: 0.3132  128->256: 0.2457  256->final: 0.0457
```

Epoch 46 (TE1):
```
mIoU:     0.67245560
mIoU@0.5: 0.67704288
S-measure: 0.82105436
F-measure (adaptive/mean/max): 0.76164780 / 0.77156566 / 0.77934830
Weighted F-measure: 0.72919945
E-measure (adaptive/mean/max): 0.86390524 / 0.86369414 / 0.86729314
MAE:      0.06012726
HCE:      154.1
```

Stats:
```
epoch=046 train_final_bce=0.0286 train_final_iou=0.0754 train_final_ssim=0.2281 train_localized_bce=0.1017 train_localized_ssim=0.2507 train_refinement_loss=0.2271 train_final_global_loss=0.1233 train_final_loss=0.2368 train_refinement_region_fraction=0.2468 train_ssim_region_fraction=0.3980 train_gate64_mean=0.6677 train_gate128_mean=0.8486 train_gate256_mean=0.4270 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Router alpha=1.000 boundary=5.2020 utility=0.6164 sampled_rho=0.1855 exploration=32.0 sampled_positive_capture=0.8394
epoch=046 eval_loss=2.0929 eval_iou=0.7617 eval_dice=0.8647 eval_gate64_mean=0.6512 eval_gate128_mean=0.8011 eval_gate256_mean=0.4062 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.7008, 0.1047, 0.0038)  128=(0.1698, 0.0244, 0.0005)  256=(0.9974, 0.8207, 0.0262)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.8000, 0.1048, 0.0031)  128=(0.2602, 0.0370, 0.0003)  256=(0.9960, 0.8705, 0.0365)
IoU32: 0.6127  IoU64: 0.6884  IoU128: 0.7253  IoU256: 0.7560  IoUfinal: 0.7617
Recovery 32->64: 0.3798  64->128: 0.3238  128->256: 0.2469  256->final: 0.0491
```

Epoch 88 (TE1):
```
mIoU:     0.66638534
mIoU@0.5: 0.67077138
S-measure: 0.81617910
F-measure (adaptive/mean/max): 0.74490278 / 0.75490082 / 0.76343813
Weighted F-measure: 0.71587148
E-measure (adaptive/mean/max): 0.85490621 / 0.85610178 / 0.86053255
MAE:      0.06377184
HCE:      151.8
```

Epoch 88 (TE1-4):
```
mIoU:     0.74046826
mIoU@0.5: 0.74624328
S-measure: 0.85370435
F-measure (adaptive/mean/max): 0.82056421 / 0.82388459 / 0.83309987
Weighted F-measure: 0.79375602
E-measure (adaptive/mean/max): 0.90647926 / 0.90421521 / 0.90851846
MAE:      0.05280797
HCE:      992.8
```

Stats:
```
epoch=088 train_final_bce=0.0258 train_final_iou=0.0652 train_final_ssim=0.2233 train_localized_bce=0.0901 train_localized_ssim=0.2441 train_refinement_loss=0.2122 train_final_global_loss=0.1142 train_final_loss=0.2203 train_refinement_region_fraction=0.2491 train_ssim_region_fraction=0.4064 train_gate64_mean=0.6408 train_gate128_mean=0.8564 train_gate256_mean=0.2903 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Router alpha=1.000 boundary=6.3993 utility=0.5567 sampled_rho=0.2207 exploration=32.0 sampled_positive_capture=0.8558
epoch=088 eval_loss=2.1453 eval_iou=0.7634 eval_dice=0.8658 eval_gate64_mean=0.6251 eval_gate128_mean=0.8406 eval_gate256_mean=0.3013 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.8631, 0.1237, 0.0025)  128=(0.1246, 0.0263, 0.0014)  256=(0.9954, 0.8976, 0.4745)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.9033, 0.1432, 0.0028)  128=(0.1613, 0.0210, 0.0005)  256=(0.9956, 0.9248, 0.3674)
IoU32: 0.6263  IoU64: 0.6939  IoU128: 0.7288  IoU256: 0.7586  IoUfinal: 0.7634
Recovery 32->64: 0.3489  64->128: 0.3013  128->256: 0.2473  256->final: 0.0372
```

## Matched utility-routing evaluation and training-path audit

Completed inference-only diagnostics for boundary-supervised global-attention SwinV2 epoch
95 (`checkpoints/prev_10/best.pt`) and utility-aware epoch 88 (`checkpoints/best.pt`) on all
470 DIS-VD images. Evaluated normal routing, uncertainty-only, uncertainty weight 2, and
dense-only predictions, with identical 1024-square preprocessing and a fixed 192-tile budget.
Saved [the report](analysis/utility_checkpoint_audit/REPORT.md), full comparison tables,
per-image records, all-tile utility counts, checkpoint/source hashes, and 4,000-resample
paired image-bootstrap intervals. No optimizer updates, checkpoint writes, or production
code changes were made. Existing unrelated workspace changes were preserved.

Normal mean per-image IoU changes from 0.75036 to 0.74814, paired delta -0.00222 with 95%
interval [-0.0104, 0.0062]. Boundary F falls from 0.79881 to 0.78424, while thin recall
increases from 0.54205 to 0.57609. Dense-only IoU is 0.74617 versus 0.74407; its difference
also has an interval spanning zero. Stage-32 IoU falls by 0.00633 [-0.0114, -0.0011], before
tile routing. Training-log IoUs are pooled ratios and should not be equated with these
per-image means. Uncertainty-only and weight 2 improve epoch-88 IoU by 0.00111 and 0.00176
relative to its normal routing, respectively, with positive paired intervals.

Normal selected-tile net utility rises from 3.379 to 4.002 pixels/tile, paired gain 0.623
[0.030, 1.223]. Beneficial/neutral/harmful fractions change from 34.65%/43.37%/21.97% to
12.34%/83.93%/3.73%. This is stronger harm avoidance with substantially worse full-population
ranking: mean within-image signed-utility Spearman falls from 0.1099 to -0.0035, and mean
positive-utility capture at 192 falls from 57.55% to 24.17%. Both checkpoints use all 1,024
tiles on the same images. Crossed-selector controls against each same utility map also show
large capture losses for the new selector. Sampled training or selected-only correlations
are conditional diagnostics and cannot substitute for this full-tile comparison.

Gate256 mean changes from 0.7165 to 0.3011, with below-0.5 fractions 10.32% and 92.44%.
Mean absolute gated inherited logits fall from 12.502 to 3.887, while residual magnitude
increases from 1.492 to 6.356. Residual-only IoU increases from 0.55706 to 0.73870, showing
that semantic work shifts toward the residual branch. This does not establish low gates
as the cause of the accuracy differences.

Controlled backward checks on six dispersed real images per checkpoint, at 256 resolution,
confirm utility gradients into shared decoder/encoder features but none directly into
semantic-logit gates, delta heads, or refiner parameters. One of five nonzero epoch-88
decoder-stage gradient pairs opposes segmentation gradients. Confidence and labels are
correctly detached. Exploration leaves current predictions and segmentation gradients
exactly unchanged; both models have zero BatchNorm modules and unchanged buffers/parameter
versions. Exploration advances RNG state and consequently changes subsequent stochastic
depth outputs, without a persistent model-state leak.

Removing boundary-forced training selection is a separate confound, including during
warmup. Normal versus forced selections differ by 11.84 versus 136.86 tiles/image across
all 470 images. On six matched native-resolution images, localized-mask pixel changes are
0.36% versus 25.43%, and dilated SSIM-mask changes are 0.30% versus 30.79%. Boundary and
dense-error supervision remain in the localized union, but selected regions and the refiner
training distribution change. A router-head-only utility-gradient ablation is justified,
with selection policy and training conditions held comparable; it is not a demonstrated
fix and does not remove global-clipping coupling or the supervision-policy confound.

## Permanent boundary component in utility routing

Added `UTILITY_FINAL_WEIGHT=0.80` to the existing absolute-epoch routing configuration.
The unchanged epoch-10 to epoch-20 ramp now reaches 80% utility and retains 20% boundary
supervision permanently by default. Epochs 0/10 use 100% boundary, epoch 15 uses 60%/40%,
and epochs 20/50 use 20%/80%. The overall routing multiplier remains 0.25. No architecture,
ranking objective, score formula, exploration policy, selection policy, segmentation loss,
encoder-freeze rule, optimizer, learning-rate schedule, acceptance rule, or tile budget changed.
Utility gradients continue through shared features; this is not the router-head-only ablation.

New checkpoint and run metadata save `final_weight`. Resume restores explicit saved values
and the absolute epoch. Older metadata missing this field uses the current configured cap,
preserving saved transition epochs and exploration counts. Actual old/utility checkpoint
metadata resumes at epochs 96/89 with the requested 20%/80% mix. Explicit weight 1.0 supports
replaying the utility-only control. The historical backward-audit script now requests that
control explicitly so changing the default does not invalidate its segmentation-gradient
subtraction. Original diagnostic artifacts remain untouched.

Single-process and DDP logs retain raw losses, sampled utility statistics, semantic gates,
and stage IoUs. Added both supervision weights, mixture-weighted losses, and effective
contributions after the 0.25 multiplier. No loss normalization or extra tuning was added.

Six real-image reduced-resolution full-model backward probes per existing checkpoint and
three native 1024-square router/input-gradient probes per checkpoint confirm finite gradients,
active boundary supervision, and unchanged checkpoint weights/buffers. The native passes
use exactly 192 prediction tiles and 32 exploratory tiles; native encoder/decoder backward
magnitudes were not measured. On utility-only epoch-88 weights, mean native weighted boundary
and utility contributions are 0.26029 and 0.09285. Boundary gradient norms exceed utility at
the router head on two of three images, while utility/input-feature gradient norms are
5.9 to 56.1 times boundary. The nominal 20%/80% coefficients therefore provide a meaningful
boundary signal but do not imply normalized loss or gradient shares. These are small-sample
probes of existing checkpoints, not outcomes of training the new mixture.

All 16 focused utility-routing, refinement-loss, and logging tests pass, including epochs
0, 10, 15, 20, and 50, checkpoint configuration round trips and legacy fallback, exact mixed
gradients, stable logging columns, and native-grid joint backward with 192 unique tiles plus
32 disjoint detached exploratory tiles. The strengthened native router-gradient assertion
also passes. See [the report](analysis/permanent_boundary/REPORT.md) and
[raw probe results](analysis/permanent_boundary/probe.json). No training run or optimizer
updates were launched. A new full-validation efficacy comparison requires a trained hybrid
checkpoint; the previous matched 470-image baselines are retained and are not equated with
sampled training capture/correlation. The neutral-collapse hypothesis remains untested by
training at this stage.

Results:

Epoch 41 (TE1):
```
mIoU:     0.66951569
mIoU@0.5: 0.67405733
S-measure: 0.81761022
F-measure (adaptive/mean/max): 0.74519384 / 0.75379195 / 0.76076811
Weighted F-measure: 0.71647156
E-measure (adaptive/mean/max): 0.85247248 / 0.85264615 / 0.85652494
MAE:      0.06432727
HCE:      152.4
```

Stats:
```
epoch=041 train_final_bce=0.0283 train_final_iou=0.0702 train_final_ssim=0.2246 train_localized_bce=0.1106 train_localized_ssim=0.2297 train_refinement_loss=0.2254 train_final_global_loss=0.1195 train_final_loss=0.2322 train_refinement_region_fraction=0.2288 train_ssim_region_fraction=0.3344 train_gate64_mean=0.6993 train_gate128_mean=0.8263 train_gate256_mean=0.6604 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Router alpha=0.800 boundary=0.5676 utility=0.9230 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0284 utility_contribution=0.1846 sampled_rho=0.1796 exploration=32.0 sampled_positive_capture=0.9616
epoch=041 eval_loss=2.1356 eval_iou=0.7617 eval_dice=0.8648 eval_gate64_mean=0.6849 eval_gate128_mean=0.7994 eval_gate256_mean=0.5958 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5088, 0.1269, 0.0062)  128=(0.1973, 0.0293, 0.0004)  256=(0.6481, 0.1339, 0.0185)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5639, 0.1303, 0.0067)  128=(0.2852, 0.0375, 0.0002)  256=(0.9288, 0.2304, 0.0311)
IoU32: 0.6205  IoU64: 0.6899  IoU128: 0.7257  IoU256: 0.7556  IoUfinal: 0.7617
Recovery 32->64: 0.3880  64->128: 0.3219  128->256: 0.2524  256->final: 0.0508
```

Epoch 56 (TE1):
```
mIoU:     0.68561221
mIoU@0.5: 0.69047320
S-measure: 0.82782428
F-measure (adaptive/mean/max): 0.76263841 / 0.77364454 / 0.78203265
Weighted F-measure: 0.73567055
E-measure (adaptive/mean/max): 0.86759806 / 0.86860724 / 0.87266549
MAE:      0.05898523
HCE:      147.5
```

Epoch 56 (TE1-4):
```
mIoU:     0.75100085
mIoU@0.5: 0.75708773
S-measure: 0.86073746
F-measure (adaptive/mean/max): 0.83066645 / 0.83429739 / 0.84317594
Weighted F-measure: 0.80461476
E-measure (adaptive/mean/max): 0.91277444 / 0.91062226 / 0.91496671
MAE:      0.04992190
HCE:      976.9
```

Stats:
```
epoch=056 train_final_bce=0.0254 train_final_iou=0.0629 train_final_ssim=0.2219 train_localized_bce=0.0975 train_localized_ssim=0.2241 train_refinement_loss=0.2096 train_final_global_loss=0.1123 train_final_loss=0.2171 train_refinement_region_fraction=0.2302 train_ssim_region_fraction=0.3401 train_gate64_mean=0.7245 train_gate128_mean=0.8706 train_gate256_mean=0.6591 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Router alpha=0.800 boundary=0.5122 utility=0.8739 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0256 utility_contribution=0.1748 sampled_rho=0.1911 exploration=32.0 sampled_positive_capture=0.9608
epoch=056 eval_loss=2.1837 eval_iou=0.7641 eval_dice=0.8663 eval_gate64_mean=0.6999 eval_gate128_mean=0.8415 eval_gate256_mean=0.6181 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4385, 0.0939, 0.0025)  128=(0.1335, 0.0238, 0.0004)  256=(0.6541, 0.1498, 0.0214)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5103, 0.1222, 0.0050)  128=(0.2116, 0.0324, 0.0002)  256=(0.8907, 0.1581, 0.0300)
IoU32: 0.6195  IoU64: 0.6920  IoU128: 0.7274  IoU256: 0.7576  IoUfinal: 0.7641
Recovery 32->64: 0.3687  64->128: 0.3176  128->256: 0.2428  256->final: 0.0541
```

Epoch 79 (TE1):
```
mIoU:     0.68189276
mIoU@0.5: 0.68674149
S-measure: 0.82746066
F-measure (adaptive/mean/max): 0.76779250 / 0.77788324 / 0.78554401
Weighted F-measure: 0.73695989
E-measure (adaptive/mean/max): 0.86896021 / 0.86863371 / 0.87226530
MAE:      0.05892305
HCE:      140.3
```

Epoch 79 (TE1-4):
```
mIoU:     0.74878930
mIoU@0.5: 0.75504094
S-measure: 0.86097636
F-measure (adaptive/mean/max): 0.83604211 / 0.83930947 / 0.84799067
Weighted F-measure: 0.80693322
E-measure (adaptive/mean/max): 0.91387651 / 0.91085662 / 0.91518857
MAE:      0.04957516
HCE:      914.8
```

Epoch 79 (VD):
```
mIoU:     0.74854817
mIoU@0.5: 0.75473961
S-measure: 0.85894600
F-measure (adaptive/mean/max): 0.83169724 / 0.83455711 / 0.84306687
Weighted F-measure: 0.80375623
E-measure (adaptive/mean/max): 0.91535625 / 0.91223602 / 0.91655925
MAE:      0.04938528
HCE:      979.5
```

Stats:
```
epoch=079 train_final_bce=0.0215 train_final_iou=0.0576 train_final_ssim=0.2194 train_localized_bce=0.0848 train_localized_ssim=0.2180 train_refinement_loss=0.1938 train_final_global_loss=0.1052 train_final_loss=0.2021 train_refinement_region_fraction=0.2311 train_ssim_region_fraction=0.3420 train_gate64_mean=0.7253 train_gate128_mean=0.8833 train_gate256_mean=0.6780 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Router alpha=0.800 boundary=0.4914 utility=0.8780 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0246 utility_contribution=0.1756 sampled_rho=0.2004 exploration=32.0 sampled_positive_capture=0.9611
epoch=079 eval_loss=2.2420 eval_iou=0.7645 eval_dice=0.8665 eval_gate64_mean=0.6941 eval_gate128_mean=0.8397 eval_gate256_mean=0.6221 semantic_selected_tiles=192.0 final_selected_tiles=192.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4139, 0.1205, 0.0013)  128=(0.1232, 0.0286, 0.0010)  256=(0.5396, 0.1523, 0.0237)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5022, 0.1479, 0.0021)  128=(0.1999, 0.0464, 0.0011)  256=(0.6929, 0.2173, 0.0417)
IoU32: 0.6247  IoU64: 0.6945  IoU128: 0.7283  IoU256: 0.7579  IoUfinal: 0.7645
Recovery 32->64: 0.3634  64->128: 0.3074  128->256: 0.2409  256->final: 0.0582
```

### Why the change: full-grid routing utility comparison

The permanent boundary component was motivated by the utility-only router's tendency to
avoid harmful corrections by selecting mostly net-neutral tiles. The previous epoch-88
checkpoint in `checkpoints/prev_10_ranked/best.pt` selected 83.93% neutral tiles with its
normal learned-plus-uncertainty score, had mean full-grid signed-utility Spearman correlation
of -0.0035, and captured only 24.17% of available positive utility at K=192. Sampled training
capture and correlation did not expose this full-population ranking failure. Retaining a
boundary signal was intended to keep selection focused on plausible correction regions
while utility supervision continued to discourage harmful corrections.

The follow-up comparison uses the same 470 DIS-VD images, 1024-square FP32 preprocessing,
1,024 nonoverlapping 32-square tiles, and 192-tile selection budget as the earlier audit.
Signed utility is binary pixels fixed minus broken relative to each checkpoint's dense
prediction. Every tile's correction is measured, including tiles that normal routing would
omit. Normal routing ranks router logits plus negative mean absolute coarse logits;
uncertainty-only omits the router logits. Both routes use the same correction map within
each checkpoint. Fractions below describe selected tiles, full-grid correlations are means
of within-image Spearman correlations over all 1,024 tiles, and capture is the fraction of
all positive signed utility selected. A net-neutral tile can still fix and break pixels.

The previous checkpoint is epoch 88; the latest `checkpoints/best.pt` is epoch 79 of the
new run; `checkpoints/best_56.pt` is epoch 56 of that run. Both newer checkpoints explicitly
save `final_weight=0.8`. Epoch numbers therefore refer to different runs when comparing
the previous checkpoint with either newer checkpoint.

| Checkpoint | Routing | Full-grid rho | Beneficial / neutral / harmful | Positive capture@192, image mean / pooled | Fixed / broken pixels, total | Net pixels, total |
| --- | --- | ---: | --- | --- | ---: | ---: |
| Previous, epoch 88 | Learned + uncertainty | -0.0035 | 12.34% / 83.93% / 3.73% | 24.17% / 32.48% | 787,728 / 426,549 | 361,179 |
| Previous, epoch 88 | Uncertainty only | 0.1143 | 37.13% / 38.79% / 24.09% | 72.60% / 69.44% | 1,561,862 / 1,164,482 | 397,380 |
| Latest, epoch 79 | Learned + uncertainty | 0.1580 | 29.01% / 59.83% / 11.16% | 46.45% / 46.48% | 1,275,055 / 681,704 | 593,351 |
| Latest, epoch 79 | Uncertainty only | 0.1325 | 35.88% / 43.80% / 20.32% | 68.70% / 67.61% | 1,691,969 / 1,143,415 | 548,554 |
| Epoch 56 | Learned + uncertainty | 0.1203 | 27.18% / 60.04% / 12.78% | 51.53% / 52.69% | 1,198,118 / 756,014 | 442,104 |
| Epoch 56 | Uncertainty only | 0.0893 | 33.99% / 43.13% / 22.87% | 70.23% / 69.57% | 1,489,473 / 1,226,489 | 262,984 |

Image-mean capture matches the earlier matched-checkpoint audit. Pooled capture divides
total selected positive utility by total available positive utility, giving more weight to
images with larger correction opportunities. These are positive *net* utility shares, not
fractions of all fixed pixels. All 470 images have defined full-grid correlations and
positive-capture ratios for every checkpoint and routing rule.

The intended reduction in neutral-heavy selection is visible in both newer checkpoints.
Compared with the previous checkpoint, the latest normal router selects 16.67 percentage
points more beneficial tiles and 24.10 points fewer neutral tiles, but also 7.43 points more
harmful tiles. Its signed-utility correlation improves by 0.1616, paired 95% interval
[0.1488, 0.1754], and image-mean positive capture rises by 22.28 percentage points
[20.40, 24.24]. Net corrections rise by 494.0 pixels/image [399.5, 591.9]. Epoch 56 also
improves over the previous normal router: correlation increases by 0.1238 [0.1111, 0.1374],
capture by 27.37 points [25.50, 29.27], and net corrections by 172.2 pixels/image
[52.5, 292.3]. This is a substantial recovery from the old utility-only behavior, with
more useful corrections and a higher harmful-selection rate.

Uncertainty-only still captures substantially more positive utility than normal routing in
every checkpoint. Normal minus uncertainty-only image-mean capture is -48.43 percentage
points [-50.83, -46.10] in the previous checkpoint, -22.25 [-24.70, -19.66] in the latest,
and -18.69 [-20.87, -16.42] at epoch 56. The newer learned scores nevertheless have better
signed-utility correlations and fewer harmful selections than uncertainty-only. Capturing
more positive utility does not guarantee greater net utility because the same selection
can also include more harmful corrections.

That tradeoff matters for the inference comparison. At epoch 56, normal routing gains
381.1 net pixels/image over uncertainty-only, paired interval [216.0, 555.1]. For the
latest checkpoint, normal routing gains only 95.3 net pixels/image [-100.9, 286.0]. Its
44,797-pixel aggregate advantage is observed, but the image-bootstrap interval includes
zero, so these data do not establish a reliable latest-checkpoint net-utility advantage
over uncertainty-only. The previous checkpoint's normal route is worse by 77.0 net
pixels/image [-208.4, 58.9], also with an interval spanning zero.

From epoch 56 to the latest checkpoint, normal routing's signed correlation improves by
0.0378 [0.0274, 0.0482] and net corrections rise by 321.8 pixels/image [182.1, 454.4],
while positive capture falls by 5.09 percentage points [-6.65, -3.51]. Later training
therefore does not improve every routing statistic. The latest checkpoint has the largest
normal-route net correction count of the three, while epoch 56 captures more of its own
available positive utility and has the stronger measured advantage over uncertainty-only.

These results are consistent with the motivation for retaining boundary supervision, but
they do not isolate its causal effect. Different checkpoints have different dense errors,
features, refiners, and available utility maps; this is not a controlled same-training-run
ablation or a crossed-selector experiment. Full-grid signed correlation remains modest,
around 60% of the newer normal selections are neutral, and a large capture gap against
uncertainty-only remains. Binary pixel utility also does not establish improvements in
IoU, HCE, topology, or independent test-set performance. Sampled training capture around
96% should still not be interpreted as full-grid capture at inference.

The reproducible analysis is [compare_routing_utility.py](analysis/compare_routing_utility.py),
with the [complete report](analysis/routing_utility_comparison/REPORT.md),
[numerical summaries and paired intervals](analysis/routing_utility_comparison/summary.json),
[per-image measurements](analysis/routing_utility_comparison/per_image.csv), and checkpoint,
source, and manifest identities saved alongside them. Intervals use 4,000 paired
whole-image bootstrap resamples with seed 1337. The previous checkpoint's existing cache
was reused only after checkpoint/model hashes and the image manifest matched, plus a fresh
first-image check of exact fixed/broken counts and selection indices (scores agreed within
the earlier audit's 1e-4 relative/absolute tolerance). For each checkpoint, full-grid cached
corrections reproduce both normal and uncertainty-only selected logits exactly on the
first image. All 1,410 image records passed count, selection, score-order, and identity
checks. No production model, training code, checkpoint, or optimizer state was changed.

#### Cross-checkpoint routing transfer and segmentation quality

The transfer control compares the boundary-only epoch-95 selector from
`checkpoints/prev_10/best.pt` with each newer 20% boundary / 80% utility selector. This is
a different baseline from the utility-only epoch-88 checkpoint above. For each new epoch,
both selectors are scored against the identical old correction map and the identical new
correction map on all 470 images. The selectors include their respective encoder/decoder
features and uncertainty scores; router weights are not transplanted into another model.
Every selection still contains 192 tiles. The complete transfer report retains absolute
correlations, fractions, image-mean and pooled capture, and fixed/broken pixel totals.

Paired differences below are new selector minus boundary-only selector on each fixed map.
Capture differences use image means and percentage points; net differences are pixels/image.
Brackets contain 95% intervals from 4,000 paired image-bootstrap resamples, seed 1337.

| New selector | Fixed correction map | Delta full-grid rho | Delta capture, pp | Delta net pixels/image |
| --- | --- | --- | --- | --- |
| Epoch 56 | Boundary-only epoch 95 | -0.0025 [-0.0066, 0.0019] | -8.40 [-10.62, -6.18] | +58.9 [-52.2, 172.4] |
| Epoch 56 | Epoch 56 | +0.0060 [0.0015, 0.0107] | -5.35 [-7.45, -3.26] | +238.4 [136.4, 342.4] |
| Latest, epoch 79 | Boundary-only epoch 95 | -0.0024 [-0.0063, 0.0015] | -11.20 [-13.10, -9.19] | +105.9 [19.3, 195.4] |
| Latest, epoch 79 | Latest, epoch 79 | +0.0025 [-0.0024, 0.0074] | -10.25 [-12.11, -8.38] | +163.6 [71.9, 257.6] |

The control narrows the earlier interpretation. Against the boundary-only selector on the
latest correction map, normal-routing rho is 0.1580 versus 0.1555, and the paired difference
is not resolved from zero. On the old correction map both new selectors have rho about
0.1075 versus the old selector's 0.1099, again with intervals spanning zero. The large
earlier rho improvement over the utility-only epoch-88 checkpoint does not establish a
large ranking improvement over the boundary-only baseline on fixed correction maps.

The more consistent difference is harm avoidance. On the epoch-56 map, the new selector
reduces harmful selections from 21.10% to 12.78%, raises neutral selections from 44.43% to
60.04%, and improves net corrections from 330,057 to 442,104 pixels. On the latest map,
harmful selections fall from 19.22% to 11.16%, neutral selections rise from 43.86% to
59.83%, and net corrections rise from 516,441 to 593,351 pixels. Image-mean positive
capture nevertheless falls from 56.89% to 51.53% on the epoch-56 map and from 56.69% to
46.45% on the latest map. The newer selectors therefore improve net correction utility
mainly through a different benefit/harm tradeoff, rather than uniformly capturing more
beneficial opportunities. Pooled capture has different weighting: it rises from 48.82% to
52.69% on the epoch-56 map, but falls from 50.68% to 46.48% on the latest map.

The epoch-79 selector also improves net utility on the old map, where the correction model
is completely unchanged; epoch 56's old-map net difference has an interval spanning zero.
These controls show selector behavior beyond changes in correction quality, but remain
comparisons of different trained end-to-end selectors. They do not isolate the causal
effect of the supervision mixture or individual router parameters.

Actual segmentation quality was then measured under normal routing, uncertainty-only, and
lambda 2 on both new checkpoints, using all 470 validation images and exactly 192 tiles
per policy. Normal score is router logits minus mean absolute coarse logits; lambda 2
doubles the latter uncertainty term, while uncertainty-only omits the router. Each policy
uses a separate direct refinement call with shared encoder/decoder/detail features. This
changes selection only, with no correction acceptance or ground-truth routing intervention.

These are image-mean metrics on the common 1024-square model grid. IoU thresholds sigmoid
probabilities at 0.5; MAE uses continuous probabilities; boundary F uses inner 3x3
morphological boundaries with two-pixel Chebyshev tolerance; thin recall measures foreground
with less than half foreground in its centered 9x9 neighborhood. They match the earlier
routing audit, rather than original-resolution test metrics or HCE.

| Checkpoint | Routing | IoU | MAE | Boundary F | Thin recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Epoch 56 | Normal | 0.748139 | 0.054041 | 0.784434 | 0.565473 |
| Epoch 56 | Uncertainty only | 0.747329 | 0.054149 | 0.782758 | 0.556315 |
| Epoch 56 | Lambda 2 | 0.748361 | 0.053969 | 0.784608 | 0.567544 |
| Latest, epoch 79 | Normal | 0.748134 | 0.051558 | 0.789507 | 0.548737 |
| Latest, epoch 79 | Uncertainty only | 0.747336 | 0.051357 | 0.789809 | 0.534986 |
| Latest, epoch 79 | Lambda 2 | 0.748449 | 0.051139 | 0.791418 | 0.541052 |

At epoch 56, uncertainty-only minus normal changes IoU by -0.000810, paired 95% interval
[-0.001423, -0.000237], boundary F by -0.001676 [-0.002991, -0.000455], and thin recall
by -0.009158 [-0.012764, -0.005713]. Its MAE increase of 0.000108 has an interval spanning
zero [-0.000009, 0.000231]. Normal routing therefore has a measured advantage on IoU,
boundary F, and thin recall, rather than merely a larger net pixel count. Lambda 2's
small point improvements over normal are unresolved for all four metrics: delta IoU
0.000222 [-0.000296, 0.000733], MAE -0.000071 [-0.000171, 0.000031], boundary F
0.000174 [-0.000764, 0.001121], and thin recall 0.002071 [-0.000147, 0.004289].

At epoch 79, uncertainty-only minus normal lowers IoU by 0.000798, interval
[-0.001574, -0.000005], and thin recall by 0.013751 [-0.016527, -0.011048]. The IoU
interval only narrowly excludes zero and these intervals are unadjusted for multiple
comparisons. Uncertainty-only improves MAE by 0.000202 [-0.000375, -0.000030], while its
boundary-F increase of 0.000302 is unresolved [-0.000868, 0.001547]. The latest learned
route's weak aggregate net-pixel advantage over uncertainty-only therefore does not imply
that segmentation metrics are interchangeable or uniformly unchanged.

Lambda 2 at epoch 79 produces a clearer tradeoff: MAE falls by 0.000419
[-0.000574, -0.000270] and boundary F rises by 0.001910 [0.000867, 0.003112], but thin
recall falls by 0.007685 [-0.009749, -0.005600]. Its IoU increase of 0.000315 remains
unresolved [-0.000391, 0.001090]. These results support a validation-set MAE/boundary-F
tradeoff at the expense of thin recall, not a general recommendation to replace normal
routing. Tuning lambda on this validation set would require independent evaluation before
claiming a general gain. No HCE or original-resolution topology conclusion follows.

Pixel utility and segmentation quality can disagree even within one checkpoint. Epoch-56
lambda 2 fixes 1,625,546 pixels and breaks 1,281,602, giving 343,944 net corrections versus
normal routing's 442,104, despite its small positive IoU point difference. At epoch 79,
lambda 2 fixes 1,852,670 and breaks 1,200,058, giving 652,612 net corrections versus
normal's 593,351, while still losing thin recall. Neither positive capture nor aggregate
binary utility is a substitute for the actual quality measurements.

An initial union-of-selected-tiles optimization stopped when its strict cache-count check
failed; those partial measurements were discarded from the final comparison. The final
run uses ordinary separate 192-tile calls. Compared with the earlier full-grid utility
cache, isolated fixed/broken totals differ by at most one pixel per image. Epoch-56 normal
has one extra fixed and one extra broken pixel overall; uncertainty-only has one extra
fixed pixel and unchanged total broken pixels (two one-pixel differences cancel). Epoch-79
normal agrees exactly, while uncertainty-only has one fewer broken pixel. All routing
indices agree exactly and scores agree within the existing 1e-4 relative/absolute tolerance.
These tiny count differences between inference runs are recorded explicitly, rather than
forcing direct segmentation measurements to inherit cached counts.

For each checkpoint, first-image repeated direct logits and the normal full-forward logits
match exactly. Original routing indices are checked on every image for normal and
uncertainty-only; lambda 2 overrides only its explicit top-192 indices. All 940 image
records (2,820 policy measurements) are complete, and checkpoint/source identities remain
unchanged. A terminated epoch-79 process resumed from its first 280 completed records with
the same source, checkpoint, and input-cache identities. All four metrics are defined on
all 470 images for every policy. Production model/training code and checkpoint weights
were not changed.

Reproduce with `.venv/bin/python -u analysis/routing_transfer_quality.py`; `--mode transfer`
uses the existing full-grid maps without GPU inference, and `--mode summarize` rebuilds
the quality summary from completed records. See the
[transfer report](analysis/routing_transfer_quality/TRANSFER_REPORT.md),
[transfer summaries](analysis/routing_transfer_quality/transfer_summary.json),
[quality report](analysis/routing_transfer_quality/QUALITY_REPORT.md), and
[quality summaries](analysis/routing_transfer_quality/quality_summary.json).
Both analyses retain per-image CSVs plus checkpoint, source, manifest, and input-cache
fingerprints in `analysis/routing_transfer_quality/`. Quality records remain resumable.

#### Remaining correction-acceptance oracle headroom

Measured inference-only acceptance headroom on epoch 79 (`checkpoints/best.pt`) with normal
lambda-1 routing, all 470 DIS-VD images, and 192 selected corrections per image. The
question is whether harmful corrections remain costly enough to motivate an acceptance
mechanism after 20% boundary / 80% utility supervision has already improved routing.
No training, optimizer updates, weight changes, or production-code changes were performed.

The earlier caches retained full-grid fixed/broken counts and policy-level quality metrics,
but not the pixel predictions needed for new acceptance measurements. Recomputed one normal
forward per image, then reused those exact corrections for all acceptance policies. Saved
packed base/refined binary masks and additive continuous-MAE differences in a compact
9.9 MB cache so future hard-acceptance analyses can run without GPU inference. Preprocessing,
1024-square grid, probability threshold 0.5, boundary F, and thin-mask definitions match
the previous reports. MAE uses FP32 sigmoid probabilities with float64 error accumulation.

Normal refinement accepts all corrections. The binary oracle accepts only tiles fixing
strictly more pixels than they break, rejecting neutral tiles too. A reject-harmful control
retains neutral tiles to isolate that choice. The local IoU oracle accepts a tile if its
presence improves actual image IoU relative to removing it from the normal prediction.
An exact IoU-optimal oracle maximizes the whole-image intersection/union ratio over every
subset of the 192 corrections, using integer fractional-programming iterations and rejecting
ratio ties. Exhaustive tests over 100 small synthetic problems verify the subset optimum;
tests also cover tile geometry and a case where IoU accepts binary-harmful corrections.

| Acceptance policy | Mean IoU | MAE | Boundary F | Thin recall | Accepted tiles/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 0.748134 | 0.051558 | 0.789507 | 0.548737 | 192.00 |
| Strict binary oracle | 0.750924 | 0.051463 | 0.792167 | 0.554144 | 55.69 |
| Reject harmful, retain neutral | 0.750909 | 0.051403 | 0.792228 | 0.553951 | 170.57 |
| IoU-optimal oracle | 0.751020 | 0.051492 | 0.791849 | 0.556188 | 54.10 |

Paired binary-oracle improvements over normal are delta IoU +0.002790, 95% interval
[0.002443, 0.003175]; MAE -0.000096 [-0.000133, -0.000062]; boundary F +0.002659
[0.001812, 0.003533]; and thin recall +0.005407 [0.004103, 0.006777]. These intervals use
4,000 whole-image bootstrap resamples with seed 1337 and no multiplicity correction.
All four aggregate changes favor binary acceptance, but that objective only maximizes
correct pixels. It worsens IoU on one image, MAE on 193, boundary F on 116, and thin recall
on 117. Those per-image tradeoffs remain present even with perfect binary-utility labels.

The IoU-optimal gain is +0.002886 [0.002534, 0.003275], only about 0.000096 beyond strict
binary acceptance. Binary acceptance therefore captures approximately 96.7% of the available
IoU-oracle improvement in this experiment. IoU-optimal acceptance improves MAE by 0.000067
[-0.000104, -0.000032], boundary F by 0.002341 [0.001447, 0.003221], and thin recall by
0.007451 [0.006076, 0.008942]. It accepts 81 binary-harmful and 145 binary-neutral tiles,
while rejecting 975 binary-beneficial tiles, illustrating that actual image IoU has a
different objective from net binary utility. It yields fewer net fixed pixels than the
binary oracle and does not maximize boundary F or MAE. The local IoU oracle is almost
identical in mean IoU; its full results remain in the report.

Of 90,240 selected tiles, 26,176 (29.01%) are beneficial, 53,994 (59.83%) neutral, and
10,070 (11.16%) harmful. Normal refinement fixes 1,275,055 pixels and breaks 681,704, net
593,351. Strict binary acceptance fixes 1,154,973 and breaks 386,927, net 768,046. The
gain is 174,695 pixels, or 371.7 pixels/image [330.3, 421.6]. Retaining neutral tiles while
rejecting harmful ones fixes 1,163,946 and breaks 395,900, with the same net 768,046. Its
IoU gain is +0.002775 [0.002428, 0.003159], nearly the strict oracle's result, while its
MAE improvement is larger: -0.000155 [-0.000182, -0.000131]. Rejecting most neutral
corrections is therefore unnecessary to realize almost all of the observed headroom.

The strict binary gain is 29.44% of the existing refiner's net correction benefit, but only
0.72% of the 24,369,339 binary errors remaining after normal refinement. Acceptance can
improve the selected corrections; it cannot recover missed corrections elsewhere or repair
arbitrary dense-prediction errors. All 192 corrections are still computed before acceptance,
so this experiment demonstrates quality headroom rather than saved refiner computation.

Harmful-tile damage below means broken minus fixed pixels within net-harmful tiles, rather
than gross broken pixels. A beneficial tile can still break pixels. Damage has median 8,
mean 17.35, p90 36, p95 56, p99 157, and maximum 989 pixels out of a 1,024-pixel tile.

| Net damage per harmful tile | Harmful tiles | Share of harmful tiles | Share of net damage |
| --- | ---: | ---: | ---: |
| 1-4 | 3,435 | 34.11% | 4.50% |
| 5-16 | 3,861 | 38.34% | 20.66% |
| 17-64 | 2,384 | 23.67% | 41.01% |
| 65-256 | 341 | 3.39% | 20.69% |
| 257-1,024 | 49 | 0.49% | 13.14% |

Most harmful tiles make small regressions: 72.45% damage at most 16 pixels, contributing
25.16% of total net damage. The largest 1% of harmful tiles contribute 19.05% of damage;
the largest 5% contribute 37.75%, 10% contribute 50.41%, and 20% contribute 66.47%. The
worst 1,007 harmful tiles, about 1.12% of all selected tiles, account for half the damage.
The distribution supports prioritizing severe failures, but damage is not confined to a
few catastrophic tiles. Across images, the worst 47 images contribute 38.03% of net harm.

Thin-structure recovery has a cost even when rejection improves aggregate thin recall.
Relative to the dense prediction, normal refinement recovers 192,405 thin pixels and loses
89,932. Harmful tiles recover 11,833 and lose 14,429. Rejecting them therefore discards
6.15% of all thin recovery, prevents 14,429 thin losses, and improves pooled thin net by
2,596 pixels. Neutral tiles recover another 856 and lose 851. Strict binary acceptance
rejects those too, leaving 179,716 thin pixels recovered and 74,652 lost, net 105,064,
versus normal's 102,473. Thus it discards 12,689 recovered thin pixels in total while
preventing 15,280 losses. Image-mean thin recall uses each image's own denominator, so its
change differs from a pooled thin-pixel fraction. A learned gate must preserve useful thin
recovery within tiles whose aggregate utility is negative, and assess per-image regressions.

Epoch 56 was inexpensive to include for cached binary-count diagnostics only. Its selected
beneficial/neutral/harmful fractions are 27.18%/60.04%/12.78%; strict binary acceptance
changes fixed/broken/net from 1,198,118/756,014/442,104 to 1,075,747/358,426/717,321.
Its binary headroom is 275,217 pixels, or 585.6 pixels/image [514.6, 661.6]. Epoch 79's
headroom is 36.52% smaller. Epoch-56 harmful-tile p99 damage is 332.6 versus 157 at epoch
79; its worst 10% of harmful tiles contribute 61.94% of damage. No new epoch-56 quality
or thin-recovery oracle results are claimed because those would require another forward pass.

Assessment: measurable acceptance headroom remains, despite improved routing. The perfect
binary oracle adds 0.279 IoU percentage points; exact IoU optimization increases the ceiling
to 0.289 points. This supports a small offline test of a lightweight harm detector, especially
for the severe tail. It does not establish enough predictable gain to justify a complex
production mechanism. A real gate will recover only part of the oracle improvement and
may reject beneficial corrections; calibration, thin-structure regressions, generalization,
and implementation cost still need evidence. No such mechanism was trained or implemented.

The [measurement report](analysis/correction_acceptance_oracle/REPORT.md),
[complete summary](analysis/correction_acceptance_oracle/summary.json),
[per-image results](analysis/correction_acceptance_oracle/per_image.csv), and
[selected-tile statistics](analysis/correction_acceptance_oracle/selected_tiles.csv) retain
all five policies, paired intervals, class accounting, severity and concentration statistics.
Reproduce with `.venv/bin/python -u analysis/correction_acceptance_oracle.py`; use
`--analyze-only` to reuse packed masks and additive error sums without GPU inference.
All 470 normal selections, fixed/broken totals, IoU, boundary F, and thin recall agree with
the preceding normal-routing audit exactly. Float64 MAE accumulation differs by at most
2.97e-8 per image. The first image's compact-cache metrics match the original direct quality
function for every policy. All source/checkpoint identities passed, all 90,240 tile records
and 2,350 image-policy records are complete, and the three focused analysis tests pass.

#### Learned correction-acceptance feasibility experiment

Started a separate frozen-model acceptance feasibility study using the epoch-79 20% boundary /
80% utility checkpoint, unchanged lambda-1 routing, and 192 selected corrections. All 3,000
DIS-TR images are assigned by source-image SHA-256 groups to 2,100 predictor-fitting images,
450 threshold-tuning images, and 450 independent confirmation images. Matching stems and
byte-identical images are checked against DIS-VD; no exclusions were needed. Tile examples
from an image remain in the same partition. DIS-VD is reserved for final head evaluation;
its feature/label extraction requires a saved policy lock. Confirmation evaluates that lock
without changing it.

The 144 deployment-available features describe coarse/refined logits, correction magnitude,
quadrant distribution, confidence, uncertainty, flip geometry, router scores, tile positions,
and pooled existing semantic/context projections. Feature extraction takes no ground truth;
signed fixed-minus-broken training labels are generated separately from DIS-TR masks.
The segmentation model remains in inference mode with all parameter gradients disabled.
Production files and checkpoint hashes are protected throughout extraction.

Predeclared candidate heads are magnitude/class-weighted ridge utility regression, logistic
harm detection, and an 80-tree shallow histogram-boosting utility regressor (maximum depth
3, at most 7 leaves). Sample weights use inverse square root of fitting-class frequency
times 1+log1p(abs utility). Thresholds sweep fixed cutoffs and predeclared score quantiles.
Conservative budgets limit both beneficial-tile false rejection and lost positive utility
to 0.1%, 0.5%, 1%, or 5% on tuning data. The primary model/threshold maximizes tuning net
saved under the 0.5% budget; default-cutoff policies are retained as diagnostics. No policy
can be selected or retuned using final DIS-VD results.

The experiment retains compact prediction/feature caches, predictor artifacts, image-level
bootstrap comparisons, complete threshold tables, and separate GPU feature/transfer and CPU
head-latency measurements under `analysis/learned_acceptance/`. Feature alignment,
zero-correction behavior, partition isolation, and magnitude-aware rejection accounting
passed four focused tests. Only the small acceptance heads are trained; no acceptance gate
is integrated into production inference.

Completed extraction of 576,000 training-only selected-tile examples and 90,240 final VD
examples, with all segmentation weights and protected production files unchanged. Head
fitting uses only 403,200 tiles from the 2,100 fitting images. Both remaining TR partitions
contain 86,400 tiles each. All 3,470 prediction/feature caches passed image identity, shape,
feature finiteness, selection uniqueness, and utility=fixed-broken checks. Exact-image SHA
groups are disjoint across fit, tune, confirmation, and VD.

Logistic regression initially hit its 300-iteration optimizer limit. Extended only its
optimization budget to 3,000 with warm start, keeping the data, objective, regularization,
features, and threshold-selection rule unchanged. It converged without a remaining warning.
The initial head/lock and uninspected confirmation outputs were archived before regenerating
the final lock; no confirmation or VD metrics informed that numerical repair. Final policy
selection still chose ridge regression. Original optimization warnings and actual iteration
budgets remain in `policy_lock.json`.

The locked primary is `ridge_b0.5`: reject only when predicted signed utility is below
-17.1479 pixels. It rejects 0.25% of tuning tiles, with 0.346% beneficial false rejection
and 0.394% positive-utility loss, satisfying both predeclared 0.5% tuning caps. Its tuning
net gain is only 0.68 pixels/image. Independent TR confirmation gives delta IoU +0.000023
[-0.000021, 0.000081] and -0.16 net pixels/image [-8.01, 6.64], totaling -71 pixels.
That does not establish a confirmation benefit. The lock was retained for final VD anyway,
rather than replacing the primary using held-out outcomes.

Final DIS-VD results, all 470 images:

| Policy | IoU | MAE | Boundary F | Thin recall | Net pixels saved vs accept-all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accept all | 0.748134 | 0.051558 | 0.789507 | 0.548737 | 0 |
| Locked ridge, b0.5 | 0.748259 | 0.051560 | 0.789709 | 0.548947 | +4,004 |
| Logistic, b0.5 | 0.748134 | 0.051558 | 0.789507 | 0.548737 | 0 |
| Boosted, b0.5 | 0.748229 | 0.051561 | 0.789692 | 0.548918 | +1,854 |
| Matched binary oracle | 0.750924 | 0.051463 | 0.792167 | 0.554144 | +174,695 |

Primary paired VD changes are delta IoU +0.000125, 95% interval [-0.000016, 0.000290];
MAE +0.000002 [-0.000009, 0.000012]; boundary F +0.000201 [-0.000011, 0.000481]; and
thin recall +0.000210 [0.000086, 0.000352]. Thin recall has a small positive change, but
IoU, MAE, and boundary-F differences remain unresolved. Net saved is +8.52 pixels/image
[-18.72, 38.59], so the +4,004 total is also inconclusive. Point gains recover only 4.47%
of the matched binary oracle's +0.002790 IoU headroom and 2.29% of its net-pixel headroom;
the latter fraction's image-bootstrap interval is [-5.42%, 9.53%].

The primary rejects 793 of 90,240 selected corrections (1.69 tiles/image): 308 harmful,
335 beneficial, and 150 neutral. Harmful recall is 3.06% [2.53%, 3.63%], rejection
precision 38.84% [32.96%, 44.96%], and beneficial false rejection 1.28% [0.99%, 1.61%].
Rejecting those tiles saves 29,151 pixels of harmful utility (16.69% of available damage,
interval [11.41%, 22.08%]), but discards 25,147 pixels of beneficial utility (3.27% of
available positive utility, interval [2.18%, 4.61%]). Most of the captured damage benefit
is canceled. The tuning cap does not transfer: beneficial false rejection rises from
0.346% on tune to 0.385% on confirmation and 1.280% on VD, while positive-utility loss
rises from 0.394% to 0.749% to 3.274%.

The boosted b0.5 policy detects 1.44% of harmful tiles, falsely rejects 0.707% of beneficial
tiles, and loses 3.00% of positive utility. Its delta IoU is +0.000095 [-0.000043, 0.000249]
and net gain +3.94 pixels/image [-22.34, 31.84], also inconclusive. The logistic 0.1% and
0.5% tuning budgets choose accept-all, recovering no headroom. Logistic discrimination is
not uniformly absent: final selected-tile harmful ROC-AUC is 0.842 and average precision
0.357 against 11.16% harmful prevalence. Those ranking statistics still do not yield useful
magnitude-aware precision at the conservative operating point.

All 15 prelocked learned policies, plus accept-all and the binary oracle, were evaluated
on confirmation and VD. More aggressive settings do not establish a robust net-pixel gain.
For example, the default logistic cutoff detects 28.49% of harmful tiles but falsely rejects
13.64% of beneficial tiles and loses 18,636 net pixels, -39.65 pixels/image
[-71.88, -7.01]. Some non-primary logistic thresholds have small positive unadjusted VD
IoU intervals, but their net-pixel intervals include zero and they lacked an established
confirmation benefit. They remain exploratory comparisons, not candidates selected using VD.
Thresholds were never retuned or switched after final evaluation.

Cost is small relative to the model. On a GTX 1650 Ti with Ryzen 7 4800H CPU and four head
threads, warm frozen forward median is 648.92 ms. Shared feature computation costs 3.98 ms,
feature transfer 0.12 ms, and primary ridge inference plus thresholding 0.247 ms (p95
0.315 ms). The summed reference increment is 4.34 ms, approximately 0.67% of frozen-forward
time. Logistic takes 0.266 ms and boosting 0.907 ms; full reference increments are 4.36 ms
and 5.00 ms. These measurements use one repeated training image and exclude production
mask-application/integration overhead. No refiner compute is avoided.

The ridge head has 145 trainable coefficients/intercept plus 288 scaler statistics and
uses 110,592 arithmetic FLOPs per image including scaling. Logistic uses 111,552 arithmetic
FLOPs plus 192 sigmoid exp evaluations. The 80-tree regressor has 1,040 nodes and uses about
15,552 additions with up to 46,080 tree comparisons per image. All policies add 192 decision
comparisons. Shared feature work is an estimated 26.46 million scalar arithmetic operations,
393,216 exp evaluations, and 4.33 million comparisons; explicit counting conventions and
the operation ledger are saved. Measured compute cost is small; predictive discrimination
and calibration in the tested heads are the practical obstacles shown by this experiment.

Assessment: do not integrate an acceptance gate from this experiment. These inexpensive
post-refinement predictors recover only a small, statistically unresolved fraction of the
oracle improvement, and the beneficial-rejection budget is unstable out of sample. The
small positive thin-recall result does not establish a general quality or net-utility gain.
This is not proof that every acceptance design fails. In particular, the frozen segmentation
model had already seen DIS-TR during its original training; its confirmation IoU is 0.949871
versus 0.748134 on VD. Training-only head labels therefore represent a substantially easier
prediction regime than VD. The study does not isolate the cause of poor transfer or evaluate
different training-data strategies, richer heads, or independent test sets. VD also appeared
in the preceding routing studies, so it is not a previously unseen research benchmark.

The concise [feasibility report](analysis/learned_acceptance/REPORT.md),
[complete threshold tables](analysis/learned_acceptance/THRESHOLDS.md),
[tuning sweep](analysis/learned_acceptance/tuning_threshold_sweep.csv),
[confirmation summary](analysis/learned_acceptance/evaluation_confirm_summary.json),
[final VD summary](analysis/learned_acceptance/evaluation_vd_summary.json),
[locked policies and model provenance](analysis/learned_acceptance/policy_lock.json),
[cost measurements](analysis/learned_acceptance/benchmark.json), and
[verification results](analysis/learned_acceptance/verification.json) retain all metrics,
paired intervals, detection ratios, utility regression diagnostics, dependencies, and hashes.
Intervals use 4,000 paired whole-image bootstrap samples with seed 1337; detection ratios
resample per-image numerators/denominators, not individual tiles. They are conditional on
the fitted heads and unadjusted for multiple comparisons. The final predictor artifacts,
policy lock, production files, and segmentation checkpoint all passed integrity checks.

The reproducible stage sequence is `extract_acceptance_study.py --stage train`,
`learn_acceptance_study.py`, `evaluate_acceptance_study.py --partition confirm`,
`benchmark_acceptance_study.py`, `extract_acceptance_study.py --stage vd`,
`evaluate_acceptance_study.py --partition vd`, then `report_acceptance_study.py`, each run
with `.venv/bin/python` from the project root and scripts under `analysis/`. Existing locked
studies refuse refitting after VD extraction. Scikit-learn 1.9.1 and joblib 1.6.0 were
installed into the project environment for this experiment; dependency versions are recorded.
The four focused tests and the temporary end-to-end synthetic fitting/sealing/evaluation
check passed. No gate was added to production inference.

#### Tile-count sweep for the latest 20/80 checkpoint

Reused `analysis/tile_budget_curve.py` for epoch 79, with all 470 DIS-VD images,
normal learned-plus-uncertainty routing at lambda=1, and K=0/48/96/192/384/1024.
Every selected correction is accepted. This experiment does not train or evaluate
an acceptance predictor. Existing weights and production code are unchanged.
The old boundary-only sweep remains in `analysis/tile_budget/`; the new artifacts
are separate in `analysis/tile_budget_latest/`.

Mean IoU at those budgets is respectively 0.741791, 0.745759, 0.746978, 0.748134,
0.750002, and 0.750514. MAE and boundary F also improve at every tested budget.
However, thin recall peaks at K=192 among the tested budgets: 0.548737, compared
with 0.548287 at K=96, 0.545212 at K=384, and 0.541069 at K=1024. The K=96 versus
K=192 thin-recall difference is unresolved by its paired interval.

Relative to K=192, K=384 improves IoU by 0.001868 (95% paired interval
[0.001189, 0.002657]), reduces MAE by 0.000737 [-0.000841, -0.000636], and
improves boundary F by 0.002582 [0.001568, 0.003872]. Its thin recall decreases
by 0.003525 [-0.005852, -0.001205]. K=1024 gains 0.002380 IoU
[0.001500, 0.003336], reduces MAE by 0.001299 [-0.001522, -0.001086], and gains
0.004079 boundary F [0.002857, 0.005511], but loses 0.007668 thin recall
[-0.010874, -0.004450]. Intervals use 4,000 paired whole-image bootstrap resamples
with seed 1337 and are unadjusted for multiple comparisons.

K=384 captures 94.1% of the observed mean IoU gain from coarse-only to full-grid
refinement, at twice the selected tile work of K=192. The remaining 640 tiles add
only 0.000512 IoU. Full-grid refinement uses 5.33 times the K=192 tile work.
K=384 is a useful higher-quality comparison point if the thin-recall loss is
acceptable; K=192 remains a reasonable compromise for thin-structure recovery.
These quality/work comparisons do not establish deployment latency or an optimal
budget. Aggregate gains also hide regressions: K=384 worsens IoU on 150 images,
and K=1024 on 170 images, relative to K=192.

Fixed/broken pixel totals are 1,275,055/681,704 at K=192,
1,972,697/1,181,562 at K=384, and 2,541,021/1,616,647 at K=1024. Net fixed pixels
increase from 593,351 to 791,135 to 924,374. This aggregate binary-pixel gain
does not imply better thin recall. The smaller K=48/96 budgets save tile work
but reduce IoU, MAE quality, and boundary F relative to K=192.

The same 1024-square preprocessing, probability MAE, two-pixel boundary tolerance,
and 9x9 thin-foreground definition are retained. Corrections are computed once in
chunks of at most 192 tiles and reused across budgets. Direct K=48 refinement and
normal K=192 forward match the reused-correction outputs exactly on the first image.
K=192 reproduces all 470 earlier IoU, boundary F, and thin-recall values exactly;
maximum MAE drift is 7.45e-9. Against the separate cached full-grid utility analysis,
fixed-pixel totals match exactly, with one fewer broken pixel on each of two images.
Checkpoint and protected production-source hashes pass before/after checks. Large
budgets expose tiles outside the trained selection distribution; the experiment
measures this checkpoint's validation behavior without retraining.

The [report](analysis/tile_budget_latest/REPORT.md),
[quality plot](analysis/tile_budget_latest/quality_vs_k.png),
[summary and intervals](analysis/tile_budget_latest/summary.json),
[per-image measurements](analysis/tile_budget_latest/per_image.csv), and
[provenance](analysis/tile_budget_latest/metadata.json) retain the full results.
Reproduce with `.venv/bin/python -u analysis/tile_budget_curve.py --latest
--output analysis/tile_budget_latest`. The full sweep took approximately 19 minutes
on the local GPU. The analysis script compiles and `git diff --check` passes.

##### Finer tile-budget intervals

Extended the epoch-79, normal lambda=1, accept-all curve with K=64, 80, 112,
128, and 160. K=192 was already present and is retained unchanged, along with
the original K=0/48/96/384/1024 results. Every point uses all 470 DIS-VD images.
`analysis/extend_tile_budget_curve.py` reconstructs the new points from cached
ungated coarse/refined binary masks, per-tile probability-error changes, and
normal routing scores. Ground truth is used only for evaluation, with no
oracle filtering or learned acceptance. No inference rerun or training is needed.

Mean IoU/MAE/boundary-F/thin-recall at the requested budgets:

| K | IoU | MAE | Boundary F | Thin recall |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.746268 | 0.052193 | 0.786403 | 0.546574 |
| 80 | 0.746667 | 0.052082 | 0.787064 | 0.547350 |
| 112 | 0.747233 | 0.051895 | 0.788164 | 0.548639 |
| 128 | 0.747466 | 0.051819 | 0.788626 | 0.548985 |
| 160 | 0.747771 | 0.051685 | 0.789148 | 0.549123 |
| 192 | 0.748134 | 0.051558 | 0.789507 | 0.548737 |

K=160 uses 16.7% fewer selected tiles than K=192, at a mean IoU cost of
0.000363 (95% paired delta interval [-0.000532, -0.000188]). MAE increases
by 0.000127 [0.000108, 0.000147], and boundary F decreases by 0.000359
[-0.000651, -0.000056]. The thin-recall delta is +0.000386
[-0.000300, 0.001102], which does not resolve an improvement. K=128 saves
one third of selected tile work, losing 0.000668 IoU [-0.000952, -0.000386].
Net fixed pixels at K=64/80/112/128/160 are respectively
379,489/421,029/485,616/512,480/555,336, versus 593,351 at K=192.

The finer points revise the earlier statement that thin recall peaks at
K=192 among tested budgets. Its highest observed mean is now at K=160,
followed by K=128, but neither difference from K=192 is resolved. K=160 is
a reasonable lower-work candidate if the small segmentation-quality loss
is acceptable. These tile-work savings are not measured runtime savings.
Larger K still improves IoU, MAE, and boundary F at every tested step.

Cache reconstruction was cross-checked on K=48/96/192 for every image:
IoU, boundary F, thin recall, and fixed/broken counts match the previous
measurements exactly. Maximum MAE drift is 5.15e-8 from FP64 accumulation
of cached FP32 absolute errors. All routing score cutoffs are strictly
separated, and each new selection is contained in the cached K=192 set.
Checkpoint and protected production-source hashes are unchanged. The cache
digest and verification results are recorded in metadata. Original rows
remain unchanged; bootstrap intervals retain 4,000 paired image resamples,
seed 1337, and no multiple-comparison adjustment.

The [updated report](analysis/tile_budget_latest/REPORT.md),
[fine-budget plot](analysis/tile_budget_latest/quality_vs_k_fine.png),
[full curve](analysis/tile_budget_latest/quality_vs_k.png), and existing
CSV/JSON artifacts now contain all 11 budgets. Reproduce the cached extension
with `.venv/bin/python analysis/extend_tile_budget_curve.py`, or run the full
inference sweep with `.venv/bin/python analysis/tile_budget_curve.py --latest`.
Both analysis scripts compile and `git diff --check` passes.

### Fine-tune with K=384

Starting from the last Epoch 79 checkpoint, training was continued to the epoch
limit of 100 with K=384. As the checkpoint maintains the last best statistics,
this did not produce a new "best" checkpoint overall. Furthermore, as the number
of tiles was significantly increased, the batch size had to be dropped from 2 to 1
on the 3060 due to VRAM constraints. The increase in compute also roughly doubled
the training time.

#### Full-validation K-sweep after K=384 fine-tuning

Reran the same 11 budgets on all 470 DIS-VD images using the new latest
checkpoint (stored epoch 99, native K=384, SHA-256
`c6b798a9b1e8233f1a4d0177bb2f8b0481cb944b81cffa583f435768baec9402`).
Normal learned-plus-uncertainty routing uses lambda=1; every selected
correction is accepted. No acceptance predictor, oracle filtering, further
training, or production-code changes are involved. Original epoch-79 results
remain separate. Values below are mean per-image quality; pixel totals are
summed over images. Delta IoU compares epoch 99 with epoch 79 at the same K.

|    K |      IoU |      MAE | Boundary F | Thin recall | Delta IoU vs epoch 79 | Net fixed pixels |
|-----:|---------:|---------:|-----------:|------------:|----------------------:|-----------------:|
|    0 | 0.719826 | 0.063578 |   0.758770 |    0.616969 |             -0.021965 |                0 |
|   48 | 0.724870 | 0.062504 |   0.768917 |    0.623620 |             -0.020889 |          435,229 |
|   64 | 0.725676 | 0.062305 |   0.770385 |    0.624618 |             -0.020593 |          511,242 |
|   80 | 0.726284 | 0.062143 |   0.771371 |    0.625243 |             -0.020382 |          570,224 |
|   96 | 0.726767 | 0.062000 |   0.772089 |    0.625476 |             -0.020211 |          621,761 |
|  112 | 0.727133 | 0.061876 |   0.772698 |    0.625428 |             -0.020099 |          665,113 |
|  128 | 0.727525 | 0.061756 |   0.773225 |    0.625535 |             -0.019941 |          709,041 |
|  160 | 0.728090 | 0.061561 |   0.774160 |    0.625379 |             -0.019681 |          773,554 |
|  192 | 0.728629 | 0.061371 |   0.774976 |    0.625063 |             -0.019505 |          832,618 |
|  384 | 0.731348 | 0.060326 |   0.779206 |    0.623717 |             -0.018654 |        1,147,884 |
| 1024 | 0.733294 | 0.059360 |   0.782692 |    0.622188 |             -0.017220 |        1,440,828 |

### K=128 primary refinement with 128 auxiliary tiles

Implemented a training-only auxiliary refiner path in both `train.py` and
`train_ddp.py`. The default joint-training settings are:

```python
PRIMARY_REFINEMENT_TILES = 128
AUX_REFINEMENT_TILES = 128
AUX_REFINEMENT_LOSS_WEIGHT = 0.1
AUX_REFINEMENT_CHUNK_SIZE = 32
```

Primary tiles remain the top K under the unchanged learned-plus-uncertainty
score. Only these 128 corrections enter the final prediction and its refined
region mask. Existing global segmentation, refinement-focused, side-stage,
semantic-gate, and boundary-router losses remain unchanged. Primary gradients
continue through the existing shared encoder/decoder/detail/projection/refiner
paths, with the original encoder-unfreezing schedule retained.

The auxiliary sampler draws 64 unique non-primary tiles from global ranks
129–384 and 64 from ranks 385–1024 per image. Counts remain configurable;
smaller grids or insufficient strata redistribute samples into the available
population. Tied scores are handled without admitting primary tiles. Sampling
uses FP32 random draws even under mixed precision. Auxiliary patches use the
same refiner weights and halo construction as primary patches. Their dense
logits, upstream detail/decoder/bottleneck features, and semantic/context
projections are computed or gathered without gradients and detached before
the auxiliary refiner. Only `refiner.*` parameters receive auxiliary
segmentation gradients, including neither the detail stem nor the refiner's
upstream projections.

Auxiliary corrections form a separate prediction over detached coarse logits,
with their own auxiliary mask. The existing `RefinementFocusedLoss` is applied
once to this prediction and added to the joint objective with weight 0.1. It
retains the boundary/coarse-error/refined-region union and dilated SSIM support.
Uncorrected pixels contribute detached constants to that auxiliary objective;
they cannot update the dense decoder. Neither the auxiliary canvas nor its
mask is supplied to the original final-prediction losses. Applying the loss
once after assembling all chunks preserves its per-image normalization exactly,
including its global region denominator, regardless of chunk size or remainder.
No loss definition in `losses.py` was changed.

Auxiliary refiner chunks use non-reentrant activation checkpointing. Like the
recurrent training path, this trades backward recomputation for lower retained
refiner-activation memory, while keeping backward/gradient accumulation under
the existing joint-training and DDP loops. Detached auxiliary corrections also
provide the utility targets. There is no separate legacy 32-tile exploratory
forward: the candidate pool is 128 primary plus 128 auxiliary tiles once
utility supervision is active. Auxiliary refiner supervision itself is active
from the start. The absolute epoch-10 to epoch-20 utility transition and final
20% boundary / 80% utility mixture, ranking objective, and combined routing
score are unchanged. Historical exploration metrics remain available, with
strata 0/1 now denoting the near/far auxiliary populations; strata 2/3 are zero.

`JointRefinementConfig` saves/restores these training settings independently of
`ModelConfig`. New and legacy-checkpoint invocations take the module constants;
resuming a joint checkpoint restores its saved settings. Setting either
`AUX_REFINEMENT_TILES=0` or `AUX_REFINEMENT_LOSS_WEIGHT=0` disables auxiliary
computation, loss, and exploratory utility candidates, giving a clean K=128-only
control. The model's default inference budget and state-dict architecture are
unchanged. Original K=192 inference remains available, and explicit primary
budget overrides also support the planned inference K=96–256 comparisons.
Training validation uses primary K only, without auxiliary corrections.

Checkpoints and run hyperparameters record the joint settings and effective
utility candidate count. Training metrics include primary/auxiliary counts,
near/far auxiliary counts, auxiliary BCE/SSIM/region diagnostics, raw auxiliary
loss and weighted contribution, plus existing routing and semantic-gate
diagnostics. Validation retains stage IoUs, recovery diagnostics, and the
evaluated primary count. Best-IoU inheritance is reset if a resumed checkpoint
was evaluated at a different K, avoiding comparisons between the old native
budget and the new primary validation budget. Optimizer state and absolute
epoch restoration are unchanged.

Verification passed 26 focused tests across auxiliary refinement, existing
utility routing, training/refinement loss, recurrent training, logging, and
semantic gates. The five new tests cover full 1024-square 128+128 selection
using a cheap deterministic encoder with the real decoder/router/refiner;
disjoint rank-stratified sampling including score ties; unchanged primary logits
and localized-loss components; auxiliary-only gradients; non-divisible chunk
sizes 3 versus 8; joint primary/routing gradients; controls and configuration
restoration; and full-graph AOTAutograd differentiation. Compiled execution may
materialize unused upstream gradients, but they are exactly zero; eager
auxiliary-only backward leaves them absent. Default K=192 and explicit K=256
inference checks pass.

A separate FP32 CUDA forward/backward probe used the real epoch-79 SwinV2
checkpoint at 256-square resolution with 8 primary and 8 auxiliary tiles. It
confirmed auxiliary-only gradient isolation and finite joint gradients in
encoder, decoder, refiner, semantic/context projections, and detail stem.
Peak allocated memory was approximately 953 MiB for this reduced probe, which
does not establish full-resolution training memory or throughput. A CPU BF16
autocast probe checks mixed-precision finite losses/gradients. Two CPU Gloo/DDP
ranks completed two joint backward passes with synchronized finite gradients.
That probe emitted a depthwise-convolution gradient-stride performance warning;
it did not affect correctness. Multi-GPU NCCL and full-resolution BF16 training
performance have not been benchmarked.

Focused tests run with `.venv/bin/python -m unittest
tests.test_auxiliary_refinement tests.test_utility_routing
tests.test_training_refinement_loss tests.test_recurrent_training
tests.test_training_logs tests.test_semantic_gates -q`.
No optimizer steps, checkpoint writes, or full training run were performed by
the sanity probes. Existing checkpoint weights remain unchanged.

---

Quick aside:

It is at this point that I have realized I should have set `interm_sup = True`,
rather than its default of `False` for correct training. This explains the 
relatively poor performance I've been seeing...

Aside over.

---

Results of that:

Epoch 43 (TE1):
```
mIoU:     0.67047561
mIoU@0.5: 0.67488421
S-measure: 0.81864366
F-measure (adaptive/mean/max): 0.75024904 / 0.75928995 / 0.76749138
Weighted F-measure: 0.72043810
E-measure (adaptive/mean/max): 0.85647710 / 0.85660097 / 0.86061964
MAE:      0.06187144
HCE:      146.2
```

Stats:
```
epoch=043 train_final_bce=0.0281 train_final_iou=0.0721 train_final_ssim=0.2255 train_localized_bce=0.1377 train_localized_ssim=0.2349 train_refinement_loss=0.2552 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2610 train_final_global_loss=0.1205 train_final_loss=0.2481 train_refinement_region_fraction=0.1790 train_ssim_region_fraction=0.2949 train_gate64_mean=0.6780 train_gate128_mean=0.8138 train_gate256_mean=0.6508 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0869 utility=0.9954 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0543 utility_contribution=0.1991 sampled_rho=0.1899 exploration=128.0 sampled_positive_capture=0.6904
epoch=043 eval_loss=2.3150 eval_iou=0.7614 eval_dice=0.8645 eval_gate64_mean=0.6760 eval_gate128_mean=0.7878 eval_gate256_mean=0.5619 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5469, 0.1713, 0.0123)  128=(0.2009, 0.0293, 0.0002)  256=(0.7082, 0.1355, 0.0220)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5439, 0.1764, 0.0150)  128=(0.2715, 0.0474, 0.0002)  256=(0.9608, 0.2416, 0.0450)
IoU32: 0.6179  IoU64: 0.6877  IoU128: 0.7228  IoU256: 0.7561  IoUfinal: 0.7614
Recovery 32->64: 0.3702  64->128: 0.3252  128->256: 0.2485  256->final: 0.0428
```

(192 tiles for evaluation)

Epoch 48 (TE1):
```
mIoU:     0.67662283
mIoU@0.5: 0.68116302
S-measure: 0.82247838
F-measure (adaptive/mean/max): 0.75867335 / 0.76868557 / 0.77639785
Weighted F-measure: 0.72927246
E-measure (adaptive/mean/max): 0.86219033 / 0.86008732 / 0.86355261
MAE:      0.06105034
HCE:      146.9
```

Epoch 48 (TE1-4):
```
mIoU:     0.74311723
mIoU@0.5: 0.74875995
S-measure: 0.85554992
F-measure (adaptive/mean/max): 0.82855835 / 0.83177839 / 0.84053758
Weighted F-measure: 0.80024591
E-measure (adaptive/mean/max): 0.90999152 / 0.90644888 / 0.91055398
MAE:      0.05088282
HCE:      991.8
```

Stats:
```
epoch=048 train_final_bce=0.0276 train_final_iou=0.0700 train_final_ssim=0.2246 train_localized_bce=0.1346 train_localized_ssim=0.2330 train_refinement_loss=0.2511 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2579 train_final_global_loss=0.1187 train_final_loss=0.2443 train_refinement_region_fraction=0.1786 train_ssim_region_fraction=0.2932 train_gate64_mean=0.6875 train_gate128_mean=0.8395 train_gate256_mean=0.6839 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.1011 utility=1.0337 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0551 utility_contribution=0.2067 sampled_rho=0.2004 exploration=128.0 sampled_positive_capture=0.7011
epoch=048 eval_loss=2.2634 eval_iou=0.7676 eval_dice=0.8685 eval_gate64_mean=0.6865 eval_gate128_mean=0.8232 eval_gate256_mean=0.5791 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5049, 0.1730, 0.0114)  128=(0.1555, 0.0233, 0.0002)  256=(0.5656, 0.1108, 0.0230)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5086, 0.1719, 0.0159)  128=(0.2144, 0.0321, 0.0001)  256=(0.9695, 0.2245, 0.0466)
IoU32: 0.6249  IoU64: 0.6949  IoU128: 0.7337  IoU256: 0.7635  IoUfinal: 0.7676
Recovery 32->64: 0.3755  64->128: 0.3198  128->256: 0.2401  256->final: 0.0305
```

## Standalone tile-budget evaluation

Added `evaluate_tile_budget.py`, defaulting to the full DIS-VD validation set
and `checkpoints/best.pt`. The evaluator uses the latest analysis budgets:
K=0, 48, 64, 80, 96, 112, 128, 160, 192, 384, and 1024. Setting
`DIS_VALIDATION=False` selects the baseline skin/test-fold settings.

Results are printed as a Markdown table with tile coverage, the same quality
metrics as `evaluate_recurrent.py`, and inference/total time per K. Predictions,
CSV/JSON summaries, plots, and reports are not saved. Each positive budget uses
the model's explicit primary-tile override; K=0 uses upsampled coarse logits.
Independent model execution repeats dense work for each K, so this is slower
than the analysis script's reused corrections. Metrics follow the standard
evaluator's source-resolution binary-mask protocol, rather than the analysis
script's 1024-grid probability MAE and boundary/thin metrics.

Results (DIS-VD):

Per-K times include cache reads and metrics, not independent inference.

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
|-----:|--------------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-------:|---------------:|
|    0 |         0.00% | 0.74530169 | 0.74993460 | 0.85446780 | 0.82748221 | 0.82994739 | 0.83911696 | 0.80133177 | 0.91500414 | 0.91158201 | 0.91560020 | 0.05192124 | 1328.2 |         823.03 |
|   48 |         4.69% | 0.74859657 | 0.75378810 | 0.85706368 | 0.82949360 | 0.83250354 | 0.84155656 | 0.80400300 | 0.91588635 | 0.91237933 | 0.91649707 | 0.05146117 | 1188.2 |         839.70 |
|   64 |         6.25% | 0.74909101 | 0.75436774 | 0.85738400 | 0.82984462 | 0.83289923 | 0.84192523 | 0.80439951 | 0.91605556 | 0.91250461 | 0.91663618 | 0.05137793 | 1162.0 |         799.92 |
|   80 |         7.81% | 0.74946002 | 0.75480079 | 0.85766096 | 0.83011781 | 0.83318704 | 0.84219009 | 0.80468239 | 0.91619310 | 0.91259096 | 0.91673232 | 0.05131340 | 1141.3 |         819.21 |
|   96 |         9.38% | 0.74981923 | 0.75522315 | 0.85790754 | 0.83039004 | 0.83347670 | 0.84245673 | 0.80497272 | 0.91627165 | 0.91269003 | 0.91683930 | 0.05125779 | 1123.4 |         779.36 |
|  112 |        10.94% | 0.75015117 | 0.75561339 | 0.85817240 | 0.83058692 | 0.83371576 | 0.84267992 | 0.80522731 | 0.91637178 | 0.91278142 | 0.91694007 | 0.05120740 | 1108.8 |         709.09 |
|  128 |        12.50% | 0.75048377 | 0.75599943 | 0.85837853 | 0.83079861 | 0.83397373 | 0.84292120 | 0.80548639 | 0.91650001 | 0.91287541 | 0.91704155 | 0.05115634 | 1095.7 |         738.55 |
|  160 |        15.62% | 0.75105502 | 0.75666670 | 0.85872387 | 0.83113592 | 0.83434730 | 0.84328043 | 0.80588652 | 0.91662823 | 0.91298815 | 0.91717053 | 0.05107378 | 1071.5 |         743.97 |
|  192 |        18.75% | 0.75153022 | 0.75723161 | 0.85902723 | 0.83140730 | 0.83465127 | 0.84355028 | 0.80620036 | 0.91674816 | 0.91306838 | 0.91726467 | 0.05099864 | 1052.1 |         742.33 |
|  384 |        37.50% | 0.75368301 | 0.75972982 | 0.86030096 | 0.83243306 | 0.83573750 | 0.84457856 | 0.80743048 | 0.91718485 | 0.91339324 | 0.91764659 | 0.05069698 |  970.7 |         739.87 |
| 1024 |       100.00% | 0.75479419 | 0.76100885 | 0.86094250 | 0.83256213 | 0.83592988 | 0.84481903 | 0.80782656 | 0.91719514 | 0.91342941 | 0.91773529 | 0.05054981 |  929.7 |         741.81 |

## Expanded native RGB detail stem

Added a configurable residual RGB enhancement branch alongside the original
24-channel native-resolution stem: 32 internal channels, 3×3 and 5×5 residual
depthwise-separable blocks, eight-group GroupNorm, SiLU, and zero-initialized
1×1 projection back to the existing interface. Auxiliary refinement now trains
the detail stem while preserving isolation from the encoder, dense decoder,
and semantic/context projections. Refiner, routing (20% boundary / 80% utility),
K=128+128 supervision, dense attention, and segmentation losses are unchanged.

Stem parameters increase from 1,512 to 5,664; total parameters increase from
29,046,427 to 29,050,579. At 1024×1024, PyTorch-counted stem FLOPs increase from
3.020 to 11.409 GFLOPs. Total K=128 inference increases from 359.557 to 367.945
GFLOPs. On the GTX 1650 Ti, batch-one eager FP32 inference averaged 602.257 ms
versus 644.291 ms (+6.98%). GroupNorm reduced the initial LayerNorm variant's
roughly 16% latency overhead. FLOP counts exclude unsupported operators.

Added strict compatible-weight initialization for standard and DDP training,
with fresh optimizer/epoch state. Legacy resume retains the original stem;
expansion can be disabled for an ablation. Existing checkpoint predictions and
tile choices are exactly preserved at initialization. Tests verify gradient
flow from both refinement losses, auxiliary dense-path isolation, checkpoint
migration, widths 24/32, compiled execution, and the full tile counts.

Both full FP32 GPU training checks exceeded 4 GB VRAM, preventing a valid peak
training-memory comparison. One full real-SwinV2-T CPU forward/backward/AdamW
step succeeded at 1024×1024 with K=128+128 and unchanged 0.2/0.8 routing weights.
No full training run was started. The regression suite had 86 passing tests
and seven pre-existing errors referring to the absent train.create_optimizer.
The final focused stem/auxiliary checks passed. See analysis/native_detail/REPORT.md,
profile.json, training_cpu.json, and profile_native_detail.py for measurements,
limitations, compatibility details, and reproduction commands. Segmentation
quality gains remain an untested hypothesis.

Results:

Epoch 30:
```
mIoU:     0.66933686
mIoU@0.5: 0.67370620
S-measure: 0.81770434
F-measure (adaptive/mean/max): 0.75000948 / 0.75852349 / 0.76523678
Weighted F-measure: 0.71991231
E-measure (adaptive/mean/max): 0.85869147 / 0.85784089 / 0.86130087
MAE:      0.06191867
HCE:      157.7
```

Stats:
```
epoch=030 train_final_bce=0.0364 train_final_iou=0.0867 train_final_ssim=0.2315 train_localized_bce=0.1712 train_localized_ssim=0.2520 train_refinement_loss=0.2972 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2954 train_final_global_loss=0.1376 train_final_loss=0.2862 train_refinement_region_fraction=0.1795 train_ssim_region_fraction=0.2932 train_gate64_mean=0.6595 train_gate128_mean=0.7331 train_gate256_mean=0.6184 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.1592 utility=0.9898 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0580 utility_contribution=0.1980 sampled_rho=0.1824 exploration=128.0 sampled_positive_capture=0.6883
epoch=030 eval_loss=2.2218 eval_iou=0.7623 eval_dice=0.8651 eval_gate64_mean=0.6638 eval_gate128_mean=0.7141 eval_gate256_mean=0.5648 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5736, 0.2142, 0.0250)  128=(0.4397, 0.0549, 0.0004)  256=(0.9310, 0.1119, 0.0146)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5785, 0.2016, 0.0156)  128=(0.5130, 0.0615, 0.0001)  256=(0.9888, 0.1881, 0.0208)
IoU32: 0.6105  IoU64: 0.6855  IoU128: 0.7254  IoU256: 0.7572  IoUfinal: 0.7623
Recovery 32->64: 0.3850  64->128: 0.3276  128->256: 0.2513  256->final: 0.0428
```

Epoch 46:
```
mIoU:     0.67081010
mIoU@0.5: 0.67527330
S-measure: 0.81781512
F-measure (adaptive/mean/max): 0.74691379 / 0.75733909 / 0.76657990
Weighted F-measure: 0.71948877
E-measure (adaptive/mean/max): 0.85613693 / 0.85717176 / 0.86144018
MAE:      0.06336786
HCE:      147.4
```

Stats:
```
epoch=046 train_final_bce=0.0285 train_final_iou=0.0721 train_final_ssim=0.2254 train_localized_bce=0.1380 train_localized_ssim=0.2370 train_refinement_loss=0.2565 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2621 train_final_global_loss=0.1209 train_final_loss=0.2492 train_refinement_region_fraction=0.1789 train_ssim_region_fraction=0.2956 train_gate64_mean=0.7128 train_gate128_mean=0.8098 train_gate256_mean=0.6097 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0843 utility=0.9626 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0542 utility_contribution=0.1925 sampled_rho=0.1998 exploration=128.0 sampled_positive_capture=0.6962
epoch=046 eval_loss=2.2416 eval_iou=0.7634 eval_dice=0.8658 eval_gate64_mean=0.6842 eval_gate128_mean=0.7669 eval_gate256_mean=0.5911 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4376, 0.1643, 0.0046)  128=(0.2244, 0.0386, 0.0004)  256=(0.9458, 0.1484, 0.0209)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5065, 0.2058, 0.0090)  128=(0.3411, 0.0649, 0.0006)  256=(0.9826, 0.2053, 0.0340)
IoU32: 0.6210  IoU64: 0.6911  IoU128: 0.7297  IoU256: 0.7584  IoUfinal: 0.7634
Recovery 32->64: 0.3774  64->128: 0.3255  128->256: 0.2472  256->final: 0.0381
```

Epoch 47 (TE1):
```
mIoU:     0.67315539
mIoU@0.5: 0.67773919
S-measure: 0.82093934
F-measure (adaptive/mean/max): 0.75031244 / 0.75986185 / 0.76787040
Weighted F-measure: 0.72116795
E-measure (adaptive/mean/max): 0.85751230 / 0.85877260 / 0.86325350
MAE:      0.06140248
HCE:      151.6
```

Epoch 47 (TE1-4):
```
mIoU:     0.74464991
mIoU@0.5: 0.75083600
S-measure: 0.85732844
F-measure (adaptive/mean/max): 0.82403661 / 0.82697509 / 0.83549431
Weighted F-measure: 0.79663555
E-measure (adaptive/mean/max): 0.90813119 / 0.90628235 / 0.91070182
MAE:      0.05100875
HCE:      954.5
```

Stats:
```
epoch=047 train_final_bce=0.0262 train_final_iou=0.0705 train_final_ssim=0.2248 train_localized_bce=0.1305 train_localized_ssim=0.2369 train_refinement_loss=0.2489 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2543 train_final_global_loss=0.1177 train_final_loss=0.2421 train_refinement_region_fraction=0.1787 train_ssim_region_fraction=0.2953 train_gate64_mean=0.7149 train_gate128_mean=0.8031 train_gate256_mean=0.6025 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0612 utility=0.9548 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0531 utility_contribution=0.1910 sampled_rho=0.1988 exploration=128.0 sampled_positive_capture=0.6966
epoch=047 eval_loss=2.1744 eval_iou=0.7688 eval_dice=0.8693 eval_gate64_mean=0.6685 eval_gate128_mean=0.7532 eval_gate256_mean=0.5909 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4367, 0.1524, 0.0044)  128=(0.2309, 0.0410, 0.0007)  256=(0.9545, 0.1780, 0.0205)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5782, 0.1764, 0.0095)  128=(0.3818, 0.0679, 0.0006)  256=(0.9307, 0.2218, 0.0414)
IoU32: 0.6244  IoU64: 0.6920  IoU128: 0.7314  IoU256: 0.7630  IoUfinal: 0.7688
Recovery 32->64: 0.3784  64->128: 0.3431  128->256: 0.2694  256->final: 0.0506
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: |
|    0 |         0.00% | 0.73324861 | 0.73785310 | 0.84821199 | 0.81024820 | 0.81203081 | 0.82083618 | 0.78328879 | 0.90498691 | 0.90326147 | 0.90798045 | 0.05308927 | 1352.2 |
|   48 |         4.69% | 0.73757751 | 0.74300212 | 0.85157182 | 0.81358540 | 0.81580211 | 0.82429846 | 0.78699082 | 0.90600593 | 0.90419549 | 0.90878673 | 0.05240645 | 1174.3 |
|   64 |         6.25% | 0.73828693 | 0.74384944 | 0.85207926 | 0.81416567 | 0.81641124 | 0.82486570 | 0.78758366 | 0.90622029 | 0.90437925 | 0.90895095 | 0.05228108 | 1138.6 |
|   80 |         7.81% | 0.73889704 | 0.74457874 | 0.85257825 | 0.81465705 | 0.81693369 | 0.82536860 | 0.78808261 | 0.90634803 | 0.90451148 | 0.90907732 | 0.05217946 | 1110.1 |
|   96 |         9.38% | 0.73935638 | 0.74513077 | 0.85293012 | 0.81504390 | 0.81733754 | 0.82574758 | 0.78846467 | 0.90649157 | 0.90464323 | 0.90920908 | 0.05209437 | 1085.4 |
|  112 |        10.94% | 0.73970874 | 0.74556027 | 0.85319674 | 0.81538375 | 0.81768210 | 0.82606450 | 0.78877466 | 0.90662352 | 0.90475129 | 0.90931797 | 0.05201900 | 1064.8 |
|  128 |        12.50% | 0.74002788 | 0.74593888 | 0.85344557 | 0.81570318 | 0.81798767 | 0.82634794 | 0.78905560 | 0.90673843 | 0.90484360 | 0.90940910 | 0.05195741 | 1047.0 |
|  160 |        15.62% | 0.74054755 | 0.74655735 | 0.85385973 | 0.81622593 | 0.81848675 | 0.82681107 | 0.78950258 | 0.90692253 | 0.90498668 | 0.90955191 | 0.05184416 | 1018.0 |
|  192 |        18.75% | 0.74096989 | 0.74706030 | 0.85420843 | 0.81664413 | 0.81888291 | 0.82717940 | 0.78985866 | 0.90708062 | 0.90509704 | 0.90966648 | 0.05175841 |  996.1 |
|  384 |        37.50% | 0.74230006 | 0.74864747 | 0.85533107 | 0.81803895 | 0.82022695 | 0.82842507 | 0.79099875 | 0.90764581 | 0.90555349 | 0.91012851 | 0.05148295 |  931.9 |
| 1024 |       100.00% | 0.74305743 | 0.74952033 | 0.85587408 | 0.81873740 | 0.82092003 | 0.82911602 | 0.79160743 | 0.90776086 | 0.90561007 | 0.91020091 | 0.05131787 |  911.0 |

## Epoch-47 expanded native-detail inference ablation

Evaluated `checkpoints/best.pt` (epoch 47, trained with 128 primary and 128
auxiliary tiles) on all 470 DIS-VD images at K=128, 192 and 384. Temporary
evaluation-only instrumentation compared the original pathway, half-strength
enhancement and full enhancement without retraining or changing production
source or checkpoint weights. Checkpoint SHA-256 remained
`3e42985cf300472568777f138c67f1aadd72f431b7b73cbc44f7046f35921919`.
Exact original-pathway restoration passed on every image. Dense features were
shared, and recomputed tile indices were identical across all variants and K.
Independent complete forwards on five dispersed images at all K confirmed
identical coarse/router logits and routing, with zero binary-mask differences
between full-stem complete forwards and chunked evaluation.

Full versus original at K=192 improved mean native-grid foreground IoU by
0.003771 (95% paired image-bootstrap interval 0.002979 to 0.004678), continuous
MAE by -0.000721 (-0.000839 to -0.000608), boundary F by 0.002903 (0.001871 to
0.003953), source-resolution HCE by -97.16 (-123.96 to -75.61), and source
weighted F by 0.001927 (0.001428 to 0.002489). Thin recall rose by 0.027976
(0.024739 to 0.031198), while thin precision fell by 0.006756 (0.003736 to
0.009906). These directions held at K=128 and 384. Intervals use 4,000 paired
whole-image resamples, seed 1337. Continuous native-grid and source integer-mask
metrics are explicitly distinguished; logged training IoU is thresholded and
pixel-pooled, and is not directly comparable to mean image IoU here.

At K=192, original/full refinement fixed 1,201,861/1,368,659 pixels and broke
871,831/809,241 pixels versus the same dense prediction. Net utility increased
from 330,030 to 559,418 pixels, an additional 488 pixels/image (381 to 598).
Full enhancement improved IoU on 363 images and worsened it on 107. Thin-recall
improvements/ties/regressions numbered 391/17/62. Half strength retained most
of the IoU/HCE improvement with better thin precision than full, but still
executes the complete enhancement branch.

The enhancement residual has substantial magnitude: mean per-image RMS ratio
1.313 relative to original features. A per-image centered linear fit explains
95.42% of residual variation on sampled spatial positions. This indicates
considerable in-sample linear predictability, not proof of semantic redundancy
or lack of functional utility. Actual synchronized eager FP32 GTX 1650 Ti
inference measured bypass/full means of 588.09/629.02 ms at K=128,
694.59/735.67 ms at K=192, and 1011.12/1051.90 ms at K=384. The branch adds
40.77 to 41.08 ms; stem-only means were 11.08/51.89 ms. This reproduces the
previous roughly 42 ms overhead and uses the prior +8.389 GFLOP estimate.

Recommendation: retain the expanded stem for this checkpoint when boundary
quality, HCE and thin recall are priorities, accepting its thin-precision and
latency costs. Prioritize dense-decoder capacity experiments before further
stem expansion: full K=192 refinement removes only 2.15% of dense binary
errors in net terms. Bypassing a jointly trained branch is not a controlled
comparison of separately trained architectures and cannot establish which
architecture deserves the compute in a new training run.

See `analysis/native_detail_ablation/REPORT.md` and `DETAILED_REPORT.md` for
tables, paired intervals, definitions and limitations; `summary.json`,
`per_image.csv`, `features.jsonl`, `benchmark.json` and the per-image records
retain the measurements. Eight representative five-panel comparisons include
boundary crops. Evaluation-only scripts and saved masks/routing support
reproduction. Cached metric ground-truth terms were verified exactly against
the original functions for all ten variants on three pre-cache images.

## Lightweight P128 residual feature mixing

Added one configurable constant-width P128 mixer after existing feature
fusion/refinement and before the semantic gate and prediction head, also
feeding P256. It uses the existing LayerNorm2d convention, depthwise 3x3,
two pointwise convolutions and GELU, with a zero-initialized final
projection. Non-reentrant activation checkpointing is enabled during
training. The expanded native RGB stem, all existing decoder blocks,
refiner, 128+128 training tile budgets, routing supervision, losses and
schedules remain unchanged.

Added strict weight-only upgrades that initialize only complete new
branches, preserve old full-resume architectures, reject unrelated missing
keys and incomplete mixer weights, and allow explicit mixer bypass for
ablation. Single-GPU and DDP initialization expose the same settings.
Checkpoint initialization uses restricted weights-only deserialization.

The mixer adds 26,656 parameters and 0.855 GFLOPs at 1024x1024. On the
available GTX 1650 Ti, eager FP32 K=192 inference medians increased from
733.92 to 736.37 ms (0.33%), with exact initial output/routing equivalence.
Both models OOM at the unchanged batch-two training configuration on this
4 GB GPU. Completed-step CUDA peaks, CUDA training-step latency, and RTX
3060 12 GB fit are unverified; failed-allocation peaks must not be used
to claim a fit. The affected architecture/refinement/routing regression
suite passed 26 tests. Added a reproducible short full-loss training-step
benchmark for the target GPU, without starting a full training run.
Both models completed real SwinV2-T, batch-two 1024x1024 CPU
forward/backward/clip/AdamW verification with encoder stages 2 and 3
unfrozen, all losses and 128+128 tiles. Losses matched exactly and the
new projection received finite nonzero gradients. Single measured CPU
training steps after warmup were 63.684 s baseline and 63.615 s with
the mixer; this does not establish CUDA training speed or a speedup.

See `analysis/p128/REPORT.md`, `cuda_fp32.json`, `cpu.json`,
`profile_p128.py`, and `tests/test_p128_mixing.py` for measurements,
verification and target-GPU reproduction instructions.

Results:

Epoch 34 (TE1):
```
mIoU:     0.68298464
mIoU@0.5: 0.68770893
S-measure: 0.82891881
F-measure (adaptive/mean/max): 0.76978856 / 0.77899360 / 0.78586075
Weighted F-measure: 0.73807697
E-measure (adaptive/mean/max): 0.86904342 / 0.86844570 / 0.87203832
MAE:      0.05728789
HCE:      159.6
```

Epoch 34 (TE1-4):
```
mIoU:     0.74208328
mIoU@0.5: 0.74809437
S-measure: 0.85768642
F-measure (adaptive/mean/max): 0.83447376 / 0.83667284 / 0.84407661
Weighted F-measure: 0.80232409
E-measure (adaptive/mean/max): 0.91195188 / 0.90854931 / 0.91304419
MAE:      0.05038961
HCE:      1019.1
```

Stats:
```
epoch=034 train_final_bce=0.0325 train_final_iou=0.0805 train_final_ssim=0.2294 train_localized_bce=0.1572 train_localized_ssim=0.2480 train_refinement_loss=0.2811 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2815 train_final_global_loss=0.1300 train_final_loss=0.2706 train_refinement_region_fraction=0.1788 train_ssim_region_fraction=0.2927 train_gate64_mean=0.6819 train_gate128_mean=0.7705 train_gate256_mean=0.6403 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.1395 utility=1.0410 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0570 utility_contribution=0.2082 sampled_rho=0.1881 exploration=128.0 sampled_positive_capture=0.6961
epoch=034 eval_loss=2.2824 eval_iou=0.7626 eval_dice=0.8653 eval_gate64_mean=0.6873 eval_gate128_mean=0.7610 eval_gate256_mean=0.5944 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5602, 0.1519, 0.0116)  128=(0.3319, 0.0307, 0.0001)  256=(0.8719, 0.0934, 0.0107)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5317, 0.1513, 0.0175)  128=(0.3748, 0.0322, 0.0000)  256=(0.9621, 0.1636, 0.0204)
IoU32: 0.6141  IoU64: 0.6880  IoU128: 0.7270  IoU256: 0.7578  IoUfinal: 0.7626
Recovery 32->64: 0.3989  64->128: 0.3436  128->256: 0.2523  256->final: 0.0451
```

Epoch 55 (TE1):
```
mIoU:     0.68389586
mIoU@0.5: 0.68858868
S-measure: 0.82781781
F-measure (adaptive/mean/max): 0.76355013 / 0.77391857 / 0.78235339
Weighted F-measure: 0.73547348
E-measure (adaptive/mean/max): 0.86609425 / 0.86605060 / 0.86975413
MAE:      0.05928628
HCE:      143.1
```

Epoch 55 (TE1-4):
```
mIoU:     0.74887316
mIoU@0.5: 0.75497795
S-measure: 0.86008056
F-measure (adaptive/mean/max): 0.83212640 / 0.83564737 / 0.84483581
Weighted F-measure: 0.80484407
E-measure (adaptive/mean/max): 0.91153482 / 0.90913739 / 0.91340077
MAE:      0.05011369
HCE:      928.6
```

Stats:
```
epoch=055 train_final_bce=0.0263 train_final_iou=0.0664 train_final_ssim=0.2231 train_localized_bce=0.1284 train_localized_ssim=0.2303 train_refinement_loss=0.2435 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2516 train_final_global_loss=0.1153 train_final_loss=0.2370 train_refinement_region_fraction=0.1789 train_ssim_region_fraction=0.2963 train_gate64_mean=0.7032 train_gate128_mean=0.8275 train_gate256_mean=0.6980 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0477 utility=0.9702 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0524 utility_contribution=0.1940 sampled_rho=0.2054 exploration=128.0 sampled_positive_capture=0.7020
epoch=055 eval_loss=2.3796 eval_iou=0.7633 eval_dice=0.8658 eval_gate64_mean=0.7095 eval_gate128_mean=0.7950 eval_gate256_mean=0.6810 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5183, 0.0949, 0.0020)  128=(0.1943, 0.0221, 0.0001)  256=(0.5532, 0.0862, 0.0169)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4819, 0.0994, 0.0034)  128=(0.2952, 0.0456, 0.0001)  256=(0.5574, 0.1196, 0.0253)
IoU32: 0.6206  IoU64: 0.6901  IoU128: 0.7303  IoU256: 0.7578  IoUfinal: 0.7633
Recovery 32->64: 0.3626  64->128: 0.3273  128->256: 0.2283  256->final: 0.0419
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.73735109 | 0.74206602 | 0.84925046 | 0.82057697 | 0.82314902 | 0.83239163 | 0.79271020 | 0.90938724 | 0.90571509 | 0.90972184 | 0.05304863 | 1335.6 |         729.70 |
|   48 |         4.69% | 0.74184276 | 0.74733936 | 0.85240879 | 0.82360539 | 0.82676607 | 0.83589292 | 0.79634546 | 0.91027135 | 0.90657915 | 0.91072474 | 0.05239881 | 1157.6 |         729.77 |
|   64 |         6.25% | 0.74254208 | 0.74816879 | 0.85286615 | 0.82412761 | 0.82733448 | 0.83644734 | 0.79688482 | 0.91041964 | 0.90669566 | 0.91086413 | 0.05228576 | 1123.3 |         762.26 |
|   80 |         7.81% | 0.74310022 | 0.74883133 | 0.85325278 | 0.82452111 | 0.82778958 | 0.83689749 | 0.79732177 | 0.91052930 | 0.90679556 | 0.91098490 | 0.05219708 | 1096.0 |         810.13 |
|   96 |         9.38% | 0.74351868 | 0.74932864 | 0.85354088 | 0.82486043 | 0.82815152 | 0.83723962 | 0.79765738 | 0.91059190 | 0.90686759 | 0.91107241 | 0.05212565 | 1074.0 |         765.05 |
|  112 |        10.94% | 0.74390822 | 0.74977965 | 0.85380600 | 0.82516389 | 0.82846954 | 0.83755026 | 0.79796179 | 0.91069025 | 0.90695375 | 0.91117073 | 0.05206057 | 1054.1 |         783.61 |
|  128 |        12.50% | 0.74422923 | 0.75015958 | 0.85403541 | 0.82541344 | 0.82873886 | 0.83780762 | 0.79821219 | 0.91077016 | 0.90702175 | 0.91124981 | 0.05200290 | 1037.5 |         757.72 |
|  160 |        15.62% | 0.74471782 | 0.75072790 | 0.85436558 | 0.82582661 | 0.82913604 | 0.83816304 | 0.79857531 | 0.91086253 | 0.90709156 | 0.91133453 | 0.05191176 | 1009.8 |         668.47 |
|  192 |        18.75% | 0.74512872 | 0.75121026 | 0.85471076 | 0.82615395 | 0.82946813 | 0.83846397 | 0.79888017 | 0.91097188 | 0.90717038 | 0.91142587 | 0.05184179 |  989.4 |         618.54 |
|  384 |        37.50% | 0.74675291 | 0.75308673 | 0.85580316 | 0.82726815 | 0.83053218 | 0.83939475 | 0.79990247 | 0.91117407 | 0.90736828 | 0.91168052 | 0.05157280 |  924.5 |         622.48 |
| 1024 |       100.00% | 0.74755480 | 0.75398495 | 0.85618621 | 0.82718642 | 0.83041335 | 0.83925499 | 0.79995643 | 0.91109621 | 0.90729680 | 0.91163593 | 0.05149392 |  898.0 |         601.48 |

## IS-Net augmentation ablation plots

Added `scripts/plot_isnet_ablation.py` to read the tabularized IS-Net
leave-one-out augmentation ablation in `RESULTS.md`, selecting only
`Binarize = False`. Each of the eight metrics gets an absolute-value plot
and a delta plot with folds TE1, TE2, TE3, TE4, TE1-4, and VD on the x-axis.
Lines represent none, Hue rotation, Saturation, Brightness/contrast, Sepia,
and All withheld. Deltas subtract the same fold's `none` baseline in the
original metric units, so positive MAE/HCE deltas indicate worse results.

Generated all 16 plots as PNG and PDF files in
`figures/isnet_leave_one_out/` using the ggplot style. Added Matplotlib to
`requirements.txt`. The script supports `--results` and `--output-dir`,
resolves default paths from its repository location, and uses a headless
backend. Reproduce with `.venv/bin/python scripts/plot_isnet_ablation.py`.
These plots use the rounded table values, so deltas retain that precision
limit and do not establish statistical significance.

Verified all 36 source rows and 32 generated files, checked representative
baseline/delta values and exclusion of the binarized table, confirmed
missing and duplicate folds raise errors, and visually inspected the mIoU
delta plot.

Removed the binarization and absolute/delta subtitles from the ablation
plots and the word "Delta" from the relative-value y-axis labels. Relative
axes retain "relative to none" to identify the baseline. Regenerated all
16 plots in PNG and PDF with the simplified labels.

## Model-processing video animation

Added `scripts/animate_inference.py`, reusing `visual_inspect.py` inference,
faithfully resized dense masks, selected-tile colors, and final purple
colorization (`hue=320`). The animation holds the input, traverses all four
dense side predictions, highlights selected tiles over the dense mask, and
ends on the final mask. Smoothstep normal crossfades use OpenCV, with frames
streamed to an MP4 writer rather than retained for the whole video.

The CLI accepts image, checkpoint, output, device, frame rate, hold and
transition durations, maximum display dimension, and optional labels.
Checkpoint configuration supplies the inference resolution; RGB conversion
and inspection preprocessing are reused. Video dimensions preserve aspect
ratio up to even-pixel rounding. Labels occupy a separate footer. This is an
illustration of prediction stages from one inference, not measured timing or
an animation of internal encoder features. It deliberately follows the
inspection script's preprocessing rather than changing model normalization.

Run `.venv/bin/python scripts/animate_inference.py --image example/20250104_142720.jpg
--output test/inference.mp4` (on one line). Defaults use `checkpoints/best.pt`
and automatically select CUDA when available, otherwise CPU.

Verified `--help`, a full CPU inference using the epoch-47 `best.pt` and the
example cat image, MP4 decoding (38 frames at 8 FPS), even output dimensions,
and visual stage order/colors. A synthetic two-stage video verified decoded
crossfade monotonicity, intermediate blending, endpoints and frame count.
Checked Python line lengths and whitespace. Smoke-test videos were written
to `/tmp/` rather than added to the repository.

## Epoch-55 P128 residual inference ablation

Evaluated all 470 DIS-VD images using `checkpoints/best.pt`, stored epoch
55, SHA-256
`90bd833873302fc73c8048143d26705d0125201b5ec4ed6d37d72d9e9f6297e0`.
This matches the checkpoint/configuration and saved evaluation associated
with the latest logged K sweep. Standalone evaluation temporarily scaled
only the actual P128 projected residual to 0, 0.5 or 1. Scale zero returned
the original input tensor itself. The expanded native RGB stem, all other
model weights, production code and checkpoint file remained unchanged.
No training or architectural changes were performed.

Measured K=0 and normal/fixed routing at K=128/192/384. Fixed routing held
the exact ordered full-strength indices on every image. Raw P32/P64
logits were bitwise identical across all scales on all 470 images. All 27
independent complete-forward comparisons matched with zero binary-mask
disagreement; the 15 full-strength comparisons also had zero maximum
refined-logit difference. Source HCE/weighted-F caching matched the
original uncached evaluator exactly on four first-image predictions.
The 9,870 image/variant records are complete, with 470 valid images for
all seven quality metrics at every variant.

| Residual scale | P128 mean IoU | P256 / K=0 mean IoU | Normal K=128 IoU | Normal K=192 IoU | Normal K=384 IoU |
|---|---:|---:|---:|---:|---:|
| Disabled | 0.691044 | 0.734490 | 0.741243 | 0.742223 | 0.744139 |
| Half | 0.700494 | 0.736919 | 0.743167 | 0.744073 | 0.745669 |
| Full | 0.698975 | 0.737456 | 0.743342 | 0.744103 | 0.745427 |

These are equal-image-weight native-grid foreground IoUs. Source integer
mask metrics and pooled study IoUs are retained separately. The sweep's
FP32 tensor-resize preprocessing differs from antialiased PIL/BF16
training validation, so the absolute IoUs are not interchangeable.

Full minus disabled improves P128 IoU by 0.007932 (95% paired bootstrap
interval 0.006092 to 0.009757), and K=0 IoU by 0.002966 (0.001482 to
0.004427). Normal K=128/192 gains are 0.002099 (0.000601 to 0.003518)
and 0.001881 (0.000344 to 0.003340). K=192 improves 310 images and
worsens 160. Intervals use 4,000 paired whole-image resamples, seed 1337,
without multiple-comparison adjustment. K=384 IoU/HCE advantages versus
disabled are uncertain.

The final benefit primarily comes from the dense starting prediction.
At fixed K=192 routing, full refinement adds 0.006648 IoU versus 0.007501
for disabled; the difference is -0.000854 (-0.001088 to -0.000625).
Net fixed-route pixel correction is 564,025/527,467/501,907 for
disabled/half/full relative to each variant's own K=0 mask. Both fixes
and breaks decrease with full strength. Normal full/disabled tile overlap
is 73.50%/78.82%/91.56% at K=128/192/384. Under a decomposition holding
disabled features fixed, changed routing contributes -0.000301 IoU at
K=128 and -0.000231 at K=192, eroding rather than explaining the gain.
Different starting error difficulty prevents interpreting smaller net
correction as proof of intrinsically worse refiner weights.

Half strength has higher P128 IoU than full by 0.001519 (0.000818 to
0.002222). Final full-minus-half IoU differences at K=128/192 are
uncertain; the K=192 point difference is only 0.000030 (-0.000718 to
0.000747). Full gives better probability MAE, boundary F and thin
precision at those K, but worse thin recall and weighted F than half.
Against disabled, full K=192 lowers HCE by 17.43 (-27.94 to -1.14),
while thin recall falls by 0.016020 (-0.018801 to -0.013328) and weighted
F has no clear benefit. Retain the learned block for this checkpoint,
without assuming full strength is the best operating point. Investigating
P256/refinement compatibility is reasonable; this does not prove P256 is
capacity-limited or attribute cross-checkpoint gains to architecture
rather than training trajectory.

Full-strength source metrics numerically reproduce the logged K sweep,
with maximum IoU/IoU@0.5 and weighted-F drift below 1.6e-7 and source
MAE drift below 1.14e-8. All HCE values round to the logged one-decimal
results. Not all eight-decimal values match exactly; strict rounding
checks and differences are reported explicitly. The source of tiny
historical aggregate drift is not established. The inference/metric run
completed in 66.1 minutes on the GTX 1650 Ti, peak allocated/reserved
CUDA memory 3,524.6/3,554.0 MiB, including complete K=384 verification.

See `analysis/p128_ablation/REPORT.md`, `TABLES.md`, `PROTOCOL.md`,
`summary.json`, matched CSVs and six balanced visual comparisons.
`analysis/p128_ablation.py`, `analysis/report_p128_ablation.py` and
`analysis/visualize_p128_ablation.py` reproduce the inference, paired
statistics and predefined worst-to-best example selection. This is a
post-training ablation of one jointly trained checkpoint, not a matched
comparison of independently trained architectures.

## Optional pooled P128 context at P256

Added the isolated global-context experiment to test whether P256 subject decisions
benefit from content-dependent global information while preserving local feature width.
The optional residual follows existing P256 fusion and precedes both its semantic gate
and prediction head. It uses 32 attention channels, two heads, 64 adaptively pooled
post-mixer P128 tokens, learned projections of 2D coordinates, and a zero-initialized
output projection. The P128 mixer remains at its trained scale. No other architectural
blocks, losses, routing, schedules, or primary/auxiliary tile settings changed.

Training uses non-reentrant residual and query-chunk checkpoints, with 1,024 queries
per chunk and shared pooled keys/values. This also bounds attention workspace when
SDPA falls back to its math implementation. Configurable embedding width and chunk
size support attention-only memory reductions. Strict initialization accepts only a
complete absent new branch, supports explicit ablation, and retains saved settings
for inference/resume. The single-GPU and DDP training entry points expose the opt-in.

Identity, content sensitivity, forced-math chunk equivalence, first-step gradient
blocking followed by nonzero internal/context gradients, placement, checkpoint
roundtrips, full-loss auxiliary backward, and existing decoder/detail regressions are
covered by focused tests. Actual trained-checkpoint FP32 inference was bit-exact at
initialization for final/coarse/router logits and tile selections. Evaluation-only
selected-query attention diagnostics are available without ordinary map retention.

The added branch has 15,120 parameters and 1.486 forward GFLOPs at 1024 resolution.
Matched total FLOPs are 368.800 versus 370.286 at K=128 and 417.962 versus 419.448
at K=192. On the GTX 1650 Ti, FP32 medians were 628.36 versus 641.67 ms at K=128
and 736.44 versus 746.37 ms at K=192. Dispatch used efficient SDPA. Both complete
batch-two FP32 CUDA training attempts ran out of memory on this 4 GB GPU, so their
partial-step memory peaks do not measure training overhead. RTX 3060 12 GB fit is
unverified and requires running the supplied full-step profiler on that hardware.
No full training run or segmentation-quality claim was made.

See `analysis/p256_context/REPORT.md`, raw benchmark JSON, `profile_p256_context.py`,
and `tests/test_p256_context.py`. Existing intermediate logits and original-resolution
metric/K-sweep evaluation paths are preserved.

A native-grid CUDA FP32 module-only backward check also verified nonzero internal
and independent P128-context gradients after one SGD update, with 368.3 MiB peak
allocated and 440 MiB reserved. These are module-only measurements. An optional
FP16 profiling attempt failed with nonfinite inference after attempted training;
fresh-model FP16 inference was subsequently finite and exactly matched. Its cause
was not isolated, so there is no validated matched FP16 training result. CPU BF16
emulation was stopped in favor of a practical native-FP32 complete-step check.

Both complete CPU FP32 configurations passed full forward/loss/backward, clipping
and AdamW with batch two, 128 primary plus 128 auxiliary tiles and 20/80 routing
supervision. Initial losses matched at 18.467329. One timed step after warmup
measured 65.835 s baseline versus 68.657 s enabled (+4.29%); this is a noisy CPU
check with synthetic inputs/targets, not a prediction of CUDA overhead or memory.
Sixteen focused regression tests passed, along with the native-grid CUDA module
backward check. No training settings were reduced to obtain these results.

Results:

Epoch 71 (TE1):
```
mIoU:     0.66744861
mIoU@0.5: 0.67205737
S-measure: 0.81760657
F-measure (adaptive/mean/max): 0.75743291 / 0.76652878 / 0.77294429
Weighted F-measure: 0.72347456
E-measure (adaptive/mean/max): 0.86440208 / 0.86212408 / 0.86564447
MAE:      0.06242451
HCE:      147.1
```

Stats:
```
epoch=071 train_final_bce=0.0220 train_final_iou=0.0594 train_final_ssim=0.2198 train_localized_bce=0.1074 train_localized_ssim=0.2226 train_refinement_loss=0.2187 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2283 train_final_global_loss=0.1066 train_final_loss=0.2160 train_refinement_region_fraction=0.1795 train_ssim_region_fraction=0.3009 train_gate64_mean=0.6872 train_gate128_mean=0.8506 train_gate256_mean=0.6352 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.9957 utility=0.9311 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0498 utility_contribution=0.1862 sampled_rho=0.2160 exploration=128.0 sampled_positive_capture=0.7216
epoch=071 eval_loss=2.4542 eval_iou=0.7630 eval_dice=0.8656 eval_gate64_mean=0.6757 eval_gate128_mean=0.8426 eval_gate256_mean=0.5970 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4930, 0.1882, 0.0112)  128=(0.1435, 0.0420, 0.0010)  256=(0.7961, 0.1461, 0.0240)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5183, 0.2073, 0.0124)  128=(0.1786, 0.0389, 0.0003)  256=(0.9077, 0.2171, 0.0412)
IoU32: 0.6186  IoU64: 0.6876  IoU128: 0.7277  IoU256: 0.7591  IoUfinal: 0.7630
Recovery 32->64: 0.3515  64->128: 0.3097  128->256: 0.2280  256->final: 0.0311
```

Epoch 85 (TE1):
```
mIoU:     0.67184898
mIoU@0.5: 0.67654730
S-measure: 0.81905308
F-measure (adaptive/mean/max): 0.75351064 / 0.76293409 / 0.77082981
Weighted F-measure: 0.72294586
E-measure (adaptive/mean/max): 0.86021892 / 0.86079451 / 0.86493846
MAE:      0.06201174
HCE:      132.8
```

Epoch 85 (TE1-4):
```
mIoU:     0.74501191
mIoU@0.5: 0.75121908
S-measure: 0.85641519
F-measure (adaptive/mean/max): 0.82502165 / 0.82795421 / 0.83678328
Weighted F-measure: 0.79752011
E-measure (adaptive/mean/max): 0.90841168 / 0.90624334 / 0.91064069
MAE:      0.05134295
HCE:      900.7
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74799962 | 0.75303278 | 0.85473255 | 0.82656704 | 0.82913928 | 0.83831561 | 0.80021352 | 0.91370177 | 0.90987840 | 0.91399250 | 0.05101265 | 1286.7 |         752.07 |
|   48 |         4.69% | 0.75175415 | 0.75752041 | 0.85767475 | 0.82902977 | 0.83214114 | 0.84128333 | 0.80326166 | 0.91446422 | 0.91062761 | 0.91488680 | 0.05042300 | 1109.7 |         757.96 |
|   64 |         6.25% | 0.75226899 | 0.75814368 | 0.85807437 | 0.82938328 | 0.83254807 | 0.84169342 | 0.80366296 | 0.91458200 | 0.91073680 | 0.91502063 | 0.05033194 | 1078.6 |         758.16 |
|   80 |         7.81% | 0.75267081 | 0.75862734 | 0.85836185 | 0.82965014 | 0.83287339 | 0.84200960 | 0.80398725 | 0.91468503 | 0.91084076 | 0.91514433 | 0.05026664 | 1053.9 |         761.98 |
|   96 |         9.38% | 0.75298195 | 0.75900897 | 0.85858092 | 0.82985183 | 0.83311172 | 0.84223960 | 0.80422716 | 0.91474019 | 0.91089536 | 0.91521206 | 0.05021394 | 1033.0 |         754.58 |
|  112 |        10.94% | 0.75326470 | 0.75935124 | 0.85884912 | 0.83007448 | 0.83334685 | 0.84247201 | 0.80445842 | 0.91478446 | 0.91097342 | 0.91530450 | 0.05016567 | 1015.6 |         934.39 |
|  128 |        12.50% | 0.75351886 | 0.75966400 | 0.85903354 | 0.83024830 | 0.83355611 | 0.84267593 | 0.80466059 | 0.91485045 | 0.91103447 | 0.91537986 | 0.05011995 |  999.0 |         715.52 |
|  160 |        15.62% | 0.75392080 | 0.76015258 | 0.85931454 | 0.83052892 | 0.83388014 | 0.84297633 | 0.80495761 | 0.91492661 | 0.91111555 | 0.91548086 | 0.05004876 |  972.1 |         656.77 |
|  192 |        18.75% | 0.75429084 | 0.76060922 | 0.85955786 | 0.83081367 | 0.83420389 | 0.84328243 | 0.80524519 | 0.91499609 | 0.91119412 | 0.91558058 | 0.04998865 |  947.8 |         668.54 |
|  384 |        37.50% | 0.75611176 | 0.76276660 | 0.86076939 | 0.83227121 | 0.83570249 | 0.84462681 | 0.80663845 | 0.91538031 | 0.91167474 | 0.91614748 | 0.04966510 |  865.2 |         745.95 |
| 1024 |       100.00% | 0.75694357 | 0.76374342 | 0.86142926 | 0.83289466 | 0.83635318 | 0.84526749 | 0.80721447 | 0.91550200 | 0.91192692 | 0.91644124 | 0.04946714 |  822.5 |         735.08 |



Stats:
```
epoch=085 train_final_bce=0.0228 train_final_iou=0.0573 train_final_ssim=0.2191 train_localized_bce=0.1054 train_localized_ssim=0.2183 train_refinement_loss=0.2145 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2261 train_final_global_loss=0.1062 train_final_loss=0.2134 train_refinement_region_fraction=0.1802 train_ssim_region_fraction=0.3012 train_gate64_mean=0.7193 train_gate128_mean=0.8709 train_gate256_mean=0.6484 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.9916 utility=0.9547 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0496 utility_contribution=0.1909 sampled_rho=0.2133 exploration=128.0 sampled_positive_capture=0.7278
epoch=085 eval_loss=2.3578 eval_iou=0.7674 eval_dice=0.8684 eval_gate64_mean=0.7131 eval_gate128_mean=0.8567 eval_gate256_mean=0.6027 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4153, 0.1740, 0.0042)  128=(0.1290, 0.0421, 0.0019)  256=(0.7486, 0.1269, 0.0252)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4351, 0.2063, 0.0047)  128=(0.1790, 0.0512, 0.0014)  256=(0.8261, 0.2428, 0.0457)
IoU32: 0.6268  IoU64: 0.6956  IoU128: 0.7327  IoU256: 0.7627  IoUfinal: 0.7674
Recovery 32->64: 0.3620  64->128: 0.3006  128->256: 0.2308  256->final: 0.0380
```

Epoch 92 (TE1):
```
mIoU:     0.67927648
mIoU@0.5: 0.68408929
S-measure: 0.82475208
F-measure (adaptive/mean/max): 0.75872830 / 0.76807646 / 0.77578386
Weighted F-measure: 0.72921603
E-measure (adaptive/mean/max): 0.86496628 / 0.86551677 / 0.86955230
MAE:      0.06094058
HCE:      136.2
```

Epoch 92 (TE1-4):
```
mIoU:     0.74614921
mIoU@0.5: 0.75228498
S-measure: 0.85790291
F-measure (adaptive/mean/max): 0.82801177 / 0.83094481 / 0.83939564
Weighted F-measure: 0.79987496
E-measure (adaptive/mean/max): 0.91022318 / 0.90796248 / 0.91223621
MAE:      0.05097272
HCE:      935.1
```

Stats:
```
epoch=092 train_final_bce=0.0193 train_final_iou=0.0548 train_final_ssim=0.2179 train_localized_bce=0.0966 train_localized_ssim=0.2149 train_refinement_loss=0.2041 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2174 train_final_global_loss=0.1011 train_final_loss=0.2032 train_refinement_region_fraction=0.1798 train_ssim_region_fraction=0.3027 train_gate64_mean=0.7202 train_gate128_mean=0.8698 train_gate256_mean=0.6276 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0035 utility=0.9471 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0502 utility_contribution=0.1894 sampled_rho=0.2208 exploration=128.0 sampled_positive_capture=0.7335
epoch=092 eval_loss=2.2182 eval_iou=0.7680 eval_dice=0.8688 eval_gate64_mean=0.6834 eval_gate128_mean=0.8280 eval_gate256_mean=0.5671 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4112, 0.1899, 0.0054)  128=(0.1308, 0.0443, 0.0030)  256=(0.8295, 0.1468, 0.0262)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5175, 0.2025, 0.0035)  128=(0.2094, 0.0587, 0.0015)  256=(0.9506, 0.2568, 0.0443)
IoU32: 0.6285  IoU64: 0.6973  IoU128: 0.7314  IoU256: 0.7636  IoUfinal: 0.7680
Recovery 32->64: 0.3620  64->128: 0.3072  128->256: 0.2415  256->final: 0.0331
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74845087 | 0.75344484 | 0.85674465 | 0.82800303 | 0.83008819 | 0.83852667 | 0.80060446 | 0.91561685 | 0.91251757 | 0.91666462 | 0.04929733 | 1298.2 |         725.24 |
|   48 |         4.69% | 0.75225740 | 0.75796647 | 0.85939902 | 0.83037177 | 0.83295085 | 0.84135671 | 0.80360307 | 0.91624881 | 0.91312281 | 0.91739598 | 0.04875513 | 1136.4 |         763.25 |
|   64 |         6.25% | 0.75270629 | 0.75850933 | 0.85968518 | 0.83065802 | 0.83327105 | 0.84168559 | 0.80393387 | 0.91632208 | 0.91319292 | 0.91748896 | 0.04867893 | 1107.7 |         765.62 |
|   80 |         7.81% | 0.75304903 | 0.75892336 | 0.85992484 | 0.83085780 | 0.83351469 | 0.84194526 | 0.80418726 | 0.91638488 | 0.91325838 | 0.91757224 | 0.04862088 | 1085.5 |         709.37 |
|   96 |         9.38% | 0.75336259 | 0.75929847 | 0.86013451 | 0.83105748 | 0.83374080 | 0.84217811 | 0.80442592 | 0.91643775 | 0.91331534 | 0.91764560 | 0.04857172 | 1067.0 |         631.88 |
|  112 |        10.94% | 0.75359585 | 0.75957764 | 0.86027658 | 0.83120577 | 0.83390474 | 0.84234579 | 0.80459603 | 0.91648614 | 0.91335771 | 0.91769843 | 0.04853270 | 1051.7 |         631.91 |
|  128 |        12.50% | 0.75385521 | 0.75988322 | 0.86044738 | 0.83134091 | 0.83406628 | 0.84252271 | 0.80477463 | 0.91650886 | 0.91338909 | 0.91774189 | 0.04849915 | 1038.3 |         630.26 |
|  160 |        15.62% | 0.75427635 | 0.76038224 | 0.86070600 | 0.83157247 | 0.83432888 | 0.84279103 | 0.80505809 | 0.91657746 | 0.91345000 | 0.91781868 | 0.04843961 | 1016.1 |         631.61 |
|  192 |        18.75% | 0.75474193 | 0.76092826 | 0.86097253 | 0.83183039 | 0.83463314 | 0.84310750 | 0.80539244 | 0.91665795 | 0.91353869 | 0.91792337 | 0.04837863 |  996.4 |         632.35 |
|  384 |        37.50% | 0.75674255 | 0.76325250 | 0.86214996 | 0.83271369 | 0.83556005 | 0.84405784 | 0.80651714 | 0.91680630 | 0.91378775 | 0.91825732 | 0.04810131 |  911.0 |         630.61 |
| 1024 |       100.00% | 0.75766420 | 0.76432167 | 0.86264079 | 0.83258114 | 0.83543245 | 0.84396426 | 0.80659496 | 0.91680355 | 0.91374125 | 0.91825770 | 0.04804696 |  854.2 |         632.96 |

## Compiled encoder unfreezing and full-encoder phase

Fixed the compiled training path retaining an autograd graph captured while the
encoder was frozen. A native CUDA FP32 minimal reproduction with default Inductor
showed that changing requires_grad, or merely wrapping the model in torch.compile
again, left newly enabled encoder parameters without gradients or optimizer updates.
Resetting compiler caches before recompiling restored gradients and matched eager
updates. The training code now uses this reset/recompile helper initially and after
each trainability transition. The DDP wrapper uses the same helper when rebuilt.
Model parameters and the existing optimizer, including its accumulated state, remain
intact across these transitions. Each transition incurs a new compilation pause.

Added UNFREEZE_ALL = 30 immediately after UNFREEZE_STAGE3_EPOCH. At zero-based
epoch 30 (displayed epoch 31), all encoder stages become trainable. For Swin this
also enables patch embedding and every patch-merging layer, which the earlier
partial-stage phases intentionally keep frozen. Resume applies the phase for its
starting epoch before compilation. Learning rates, losses and tile budgets remain
unchanged. Full-encoder activation memory can rise; RTX 3060 training fit for this
new phase has not been measured.

Replaced the obsolete learning-rate-scheduler tests, which called missing functions,
with six regression tests covering schedule boundaries and resumed epoch selection,
the full Swin parameter mask, eager and compiled gradients/updates, and preservation
of optimizer state. All six passed, including default CUDA Inductor with AMP and
TF32 disabled. A real Swin CPU backward at the full-unfreeze threshold also produced
finite gradients for every encoder parameter and nonzero gradients in all eight
feature groups. No full training run was started.

## Controlled P256 attention inference study

Added an evaluation-only P256 residual/context ablation harness for the saved epoch-92
and epoch-85 checkpoints. It compares zero, half, and full projected residuals, plus
one-token global context and uniform aggregation of the existing 64 projected values.
The purpose is to separate direct dense-stage benefit, refinement conditioning, and
routing effects before changing architecture or training. Production sources and
checkpoint weights remain untouched by the study. The harness asserts identical
upstream logits and exact ordered fixed routing, reuses established source metrics,
and records selected-query attention diagnostics without all-query attention maps.
Completed all 470 DIS-VD images for both requested checkpoints. Epoch 92 uses
K=0/128/192/384 for residual scaling; epoch 85 repeats K=0/128/192, omitting its
optional K=384 because source-resolution metrics dominate runtime. Both context
interventions include K=0 and normal/fixed K=192. Tables, per-image records, paired
4,000-draw bootstrap intervals, HCE distributions, comparisons, query maps, and the
combined report are under `analysis/p256_attention/`.

At epoch 92, full-minus-disabled native dense mIoU is +0.000580 (95% interval
0.000014 to 0.001176), while the source-protocol IoU interval crosses zero. Dense S,
E, boundary F, and thin recall improve; weighted-F and HCE gains are uncertain,
thin precision decreases, and continuous native MAE worsens. At epoch 85, dense IoU
benefit is uncertain and S/E/weighted F deteriorate, despite a small HCE improvement.
Normal attention beats global-average/uniform context on several structural metrics,
but the interventions do not establish content-only or distant semantic reasoning.

Full attention worsens normal K=192 mIoU by 0.000928 and HCE by 51.14 at epoch 92;
at epoch 85 the changes are -0.000968 and +29.98, with intervals excluding zero.
The prescribed fixed-routing control largely removes the IoU deficit. At epoch 92,
the native mIoU decomposition is dense start +0.000580, fixed-tile incremental-gain
difference -0.000312, and routing difference -0.001195. Smaller incremental gains
alone do not establish an intrinsically worse refiner. Full strength is inferior to
half for normal K=128/192 final IoU/HCE in both checkpoints. Disabled has the best
tested final IoU/HCE at those budgets. These inference interventions do not compare
independently trained architectures and do not justify adding capacity.

Epoch 92 has 48.64 higher full-strength K=192 HCE than epoch 85. Of this point gap,
27.48 remains with attention disabled, and 21.16 is the increased attention penalty.
The dense attention HCE effect did not clearly change. HCE tail analyses show that
a few complex images amplify the final regression but do not fully explain it.

All upstream-logit and exact ordered fixed-routing assertions passed, as did all 45
direct-forward checks (zero binary disagreement and recorded full-strength logit
difference). Peak recorded allocation was 3.341 GB, below the 4 GiB GPU capacity.
Previous sweep metrics reproduce within 3.26e-8 for the normalized values checked
and HCE's printed precision, rather than every printed final decimal. Three targeted
harness tests passed. An unexplained SIGTERM interrupted epoch 85 after 13 completed
records; verified resume preserved their evaluator identities and finished the other
457. Resume bookkeeping now handles JSON tuple/list round trips and rejects changed
weights or inputs. No training or production architecture change was performed.

The available local CSV is from the earlier P128 run and does not establish the P256
run's LR history. Both requested checkpoints save decoder/encoder rates 0.0002 and
0.00001, consistent with available constant-LR training code and no cosine scheduler.
The matching run log is unavailable, so the complete LR trajectory cannot be audited.

## P256 reverse cross-routing diagnostic

Added a standalone 2x2 feature/selector evaluation to test whether full-attention
refinement benefits from the disabled-attention selector. The diagnostic retains
production routing (learned score minus pooled absolute coarse logits), transfers
only ordered indices, and recomputes corrections using each feature state's own
coarse and semantic features. It records routing rank correlations, score components,
exclusive-set correction utilities, and evaluation-only score-component swaps.
The same prior source/native metric implementations and 4,000-draw paired bootstrap
protocol are reused. Completed all 470 DIS-VD images at epochs 92 and 85 for all
four combinations at K=128/192. The optional K=384 and half-strength branches were
omitted to prioritize the full factorial experiment. No production or training change
was made. Reports, paired intervals, component diagnostics, per-selected-tile utilities,
and improvement/regression visualizations are in `analysis/p256_cross_routing/`.

At epoch 92, reverse routing improves K=192 native mIoU by 0.001206 (95% interval
0.000876 to 0.001587) and lowers HCE by 56.41 (-74.84 to -40.47) relative to normal
full attention. Against disabled features with disabled routing, native IoU improves
only 0.000278 with an interval crossing zero; HCE improves 5.27 (-9.11 to -1.94).
Epoch 85 confirms the routing rescue (+0.000924 IoU, -30.96 HCE), but has no clear
IoU/HCE feature advantage and retains a weighted-F deficit versus disabled attention.
Feature-by-selector IoU/HCE interactions are small and uncertain, while weighted F
and thin metrics show some interactions; additivity was not assumed.

Disabled-only replacements have higher full-refiner net utility: +163.76 native
pixels/image at epoch 92 and +80.61 at epoch 85, with positive paired intervals.
They also break more pixels; gains arise from more productive structure/boundary
coverage rather than uniformly safer refinement. Component swaps differ between checkpoints: disabled uncertainty is beneficial and disabled learned scores harmful
at epoch 85; at epoch 92 learned-score swaps help reliably and uncertainty has a
larger but noisier point effect. A single universal scoring culprit is not established.

The pre-attention full-pass tensor is exactly equal to the disabled decoder tensor
on every image, supporting a future one-pass scoring hypothesis using existing
pre-attention router inputs and an auxiliary coarse-logit branch. This candidate
was not implemented in production and no deployment latency was inferred from the
shared-work harness. The result supports a small parity/cost experiment, not added
capacity or an independently trained architectural superiority claim.

All normal selectors exactly reproduce earlier ordered tile indices. Repeated masks
have only five binary-pixel disagreements at epoch 92 and eighteen at epoch 85 across
the saved configurations; HCE means reproduce exactly. Direct reverse-production
checks, upstream equality, ordered cross-routing, checkpoint/source hashes, tile
utility sums, report links, syntax checks, and 100-character Python line limits pass.

### P256 attention cost and semantic-error localization

Added standalone evaluation instrumentation for one-pass pre-attention scoring and
stage-error localization, to determine whether the small corrected-routing benefit
justifies P256 attention and where an earlier context experiment would be informative.
The scoring prototype reuses the fused pre-attention tensor, existing router, gate,
and delta heads. Its auxiliary coarse logits supply only routing uncertainty; full
attention features and coarse logits still supply segmentation and refinement.
Production model/training code and checkpoint weights are unchanged. The analysis
separates annotation disagreement and measurable region geometry from subjective
claims about subject interpretation. Results are recorded in
`analysis/p256_semantic_cost/`.

Completed primary epoch-92 stage localization on all 470 DIS-VD images. Disabled
P256 errors overlap P32/P64 errors by 74.0%/82.2% of pixels. Even beyond 32 pixels
from the annotation boundary, the overlap is 75.4%/86.5%; later stages mainly improve
boundary/structure coverage while deep FP persists or increases. They still fix
more pixels than they break. Persistent geometry is not automatically a semantic
label; reviewed pull-ring, rack, staircase, shadow, and drying-rack cases support
subject/extent hypotheses, while tree/centipede cases demonstrate useful late detail.

The evaluation-only one-pass scorer exactly reproduces prior ordered selectors and
binary masks on all 470 images at the checked budgets. Thirty-six direct continuous
logit comparisons across both checkpoints and budgets are bitwise identical. Full
refinement features/coarse logits and upstream outputs are preserved. Checkpoint and
production-source hashes remain unchanged. No training or new P32/P64 module was run.

Isolated GTX 1650 Ti FP32 complete-forward medians at K=192 are 742.9 ms disabled,
754.2 ms full/normal, and 754.6 ms full/pre-routing. Corrected attention adds 11.7 ms
(1.6%); its scoring branch adds approximately 0.4 ms and 0.25 MiB peak allocation,
with no parameters. Full/pre inference peaks at 1,115.10 MiB allocated. File-to-native-
mask pipeline medians are 990.9/1,004.5/1,011.4 ms. Initial overlapping diagnostic
timings were discarded and replaced by this separate isolated benchmark.

Attention is not boundary-only: 35.5% of fixed pixels and 21.1% of broken pixels are
more than 32 pixels from the annotation boundary, accounting for most net pixel
benefit. Its corrected-routing final advantage remains small and checkpoint-dependent,
with worse continuous MAE and a thin precision/recall tradeoff. The report recommends
removing P256 for a matched one-versus-two P32-block training experiment, with a fresh
attention-disabled reference, rather than treating earlier-context benefit as proven.
Additional P64 design and further P256 capacity are not justified by these diagnostics;
optimization/augmentation remains the fallback. Reports, metric tables, paired intervals,
15 case sheets, four detail crops, and provenance are in `analysis/p256_semantic_cost/`.

Historical coarse-stage reproduction differs on a few images by at most 0.000007994
IoU. Targeted affected-image reruns show zero difference between the old logit>=0 and
current sigmoid>0.5 conventions, so thresholding does not explain these discrepancies.
Repeated FP32 variation remains, with no verified backend cause; precision and attention
query chunks were unchanged. Current paired upstream/features and final-mask checks
remain exact. The numerical deviations and threshold diagnosis are retained explicitly.

### Matched P32 semantic-width experiment

Added a default 768-to-256 seed projection, exactly one four-head global P32
attention block with the existing 4x MLP and residual scales, and a 256-to-112
post-attention projection. The hypothesis is that retaining more encoder semantics
before global processing improves annotated-subject interpretation and persistent
foreground/background errors, while the existing decoder recovers spatial detail.
`p32_attention_dim=112` supplies the matched narrow model with an identity output
projection and its original P32 computation. Both variants disable P256 context
entirely by default, preserving its normal fusion, gates, prediction, router,
uncertainty scoring, tile budgets and correction insertion. Historical P256
attention remains explicitly selectable. P32 uses non-reentrant activation
checkpointing; P64/P128/P256, expanded detail stem, sparse refiner, auxiliary
isolation, 128+128 supervision, 20/80 router mixture and training schedule are
unchanged. Explicit zero-primary inference returns dense logits without refinement.

Single-device and DDP training propagate the width choice. Weight-only checkpoint
initialization explicitly validates and replaces incompatible P32 tensors, reports
all changed/missing P32 and removed P256 keys, and rejects unrelated incompatibilities,
including absent downstream branches declared by the source configuration.
Strict resume/evaluation preserves old saved widths and P256 settings. Exact tensor
comparisons against `checkpoints/best.pt` verified preservation of 465 compatible
expanded-model tensors and 481 narrow-model tensors. All 18 expanded P32 tensors
are newly initialized, while compatible encoder/decoder/router/detail/refiner
weights survive. Architecture migration starts a fresh optimizer.

Added targeted structural/gradient/checkpoint tests and `profile_p32_width.py` for
actual module counts, static FLOP counts, full-resolution inference, and bounded
complete training-step measurements. Existing routing, native-detail, auxiliary,
semantic-gate and P128 regression tests passed. Expanded total parameters are
29,854,819 versus 29,077,235 matched narrow and 29,092,355 previous with P256.
Counted K=128 compute is 370.992/368.800/370.286 GFLOPs respectively, excluding
routing bookkeeping. GTX 1650 Ti FP32 full inference passed K=0/128/192; matched
K=128 means were 647.5 ms expanded and 645.4 ms narrow, with approximately 3.8 MiB
additional peak allocated inference memory. Sequential timings do not establish a
statistically reliable speed difference. Diagnostic batch-2 FP32 GPU steps both
ran out of 4GB memory during forward; successful RTX 3060 BF16 peak memory and
12GB fit remain unverified, with no batch, resolution or tile reduction. The
report and raw measurements are in `analysis/p32_width/`. No full training run or
accuracy claim was made; quality must compare separately trained matched models
and refinement gains against each model's own dense prediction.

Both real-model CPU FP32 complete steps passed at 1024x1024 and batch 2 with
128 primary and 128 auxiliary tiles, all training losses, 20/80 router supervision,
backward and AdamW, with every expanded P32 tensor receiving finite nonzero
gradients. All encoder stages were unfrozen for this stress test. Single sequential
CPU samples took 75.974 seconds narrow and 69.386 seconds expanded; this noisy
negative difference is not evidence of a width-induced speedup or an estimate of
CUDA training overhead. Four width tests, four bottleneck tests and 24 related
regression tests passed. Successful full-step CUDA VRAM and the RTX 3060 BF16 fit
still require target-hardware verification.

Results:

Epoch 49 (TE1):
```
mIoU:     0.67987540
mIoU@0.5: 0.68437340
S-measure: 0.82374350
F-measure (adaptive/mean/max): 0.75418559 / 0.76396537 / 0.77259547
Weighted F-measure: 0.72719390
E-measure (adaptive/mean/max): 0.85836239 / 0.85947333 / 0.86396173
MAE:      0.06071287
HCE:      144.6
```

Stats:
```
epoch=049 train_final_bce=0.0263 train_final_iou=0.0681 train_final_ssim=0.2240 train_localized_bce=0.1286 train_localized_ssim=0.2332 train_refinement_loss=0.2451 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2518 train_final_global_loss=0.1163 train_final_loss=0.2389 train_refinement_region_fraction=0.1787 train_ssim_region_fraction=0.2954 train_gate64_mean=0.7667 train_gate128_mean=0.8119 train_gate256_mean=0.6517 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0595 utility=0.9932 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0530 utility_contribution=0.1986 sampled_rho=0.2029 exploration=128.0 sampled_positive_capture=0.7027
epoch=049 eval_loss=2.3888 eval_iou=0.7573 eval_dice=0.8619 eval_gate64_mean=0.7485 eval_gate128_mean=0.7913 eval_gate256_mean=0.6214 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3607, 0.0446, 0.0023)  128=(0.2123, 0.0480, 0.0009)  256=(0.7140, 0.1505, 0.0166)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4088, 0.0690, 0.0053)  128=(0.2821, 0.0698, 0.0005)  256=(0.7874, 0.2067, 0.0233)
IoU32: 0.6134  IoU64: 0.6846  IoU128: 0.7239  IoU256: 0.7526  IoUfinal: 0.7573
Recovery 32->64: 0.3715  64->128: 0.3167  128->256: 0.2334  256->final: 0.0362
```

Epoch 51 (TE1):
```
mIoU:     0.68818165
mIoU@0.5: 0.69308073
S-measure: 0.82957456
F-measure (adaptive/mean/max): 0.77388863 / 0.78388310 / 0.79133241
Weighted F-measure: 0.74378777
E-measure (adaptive/mean/max): 0.87119257 / 0.87074346 / 0.87430395
MAE:      0.05816173
HCE:      141.6
```

Epoch 51 (TE1-4):
```
mIoU:     0.74648226
mIoU@0.5: 0.75266477
S-measure: 0.85877056
F-measure (adaptive/mean/max): 0.83623128 / 0.83935942 / 0.84764395
Weighted F-measure: 0.80604368
E-measure (adaptive/mean/max): 0.91333323 / 0.90994460 / 0.91434508
MAE:      0.05017176
HCE:      948.6
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.73780125 | 0.74262510 | 0.85056785 | 0.82452388 | 0.82727238 | 0.83656927 | 0.79576486 | 0.91294677 | 0.90963125 | 0.91368878 | 0.05257006 | 1344.2 |         699.44 |
|   48 |         4.69% | 0.74164963 | 0.74724336 | 0.85340920 | 0.82827873 | 0.83127534 | 0.83995002 | 0.79923057 | 0.91390755 | 0.91018224 | 0.91432912 | 0.05193279 | 1180.4 |         672.47 |
|   64 |         6.25% | 0.74225928 | 0.74798398 | 0.85385929 | 0.82896275 | 0.83195960 | 0.84052798 | 0.79979340 | 0.91411455 | 0.91028112 | 0.91445543 | 0.05181672 | 1148.3 |         847.07 |
|   80 |         7.81% | 0.74269685 | 0.74851656 | 0.85417124 | 0.82949662 | 0.83248344 | 0.84096848 | 0.80020384 | 0.91426337 | 0.91035909 | 0.91455918 | 0.05172902 | 1122.4 |         712.50 |
|   96 |         9.38% | 0.74307901 | 0.74898127 | 0.85447165 | 0.82991389 | 0.83294529 | 0.84135409 | 0.80056837 | 0.91436401 | 0.91042405 | 0.91465076 | 0.05165287 | 1102.8 |         697.98 |
|  112 |        10.94% | 0.74337530 | 0.74934009 | 0.85469684 | 0.83033031 | 0.83334083 | 0.84169037 | 0.80087123 | 0.91447783 | 0.91046034 | 0.91470924 | 0.05158752 | 1084.8 |         707.20 |
|  128 |        12.50% | 0.74365448 | 0.74967888 | 0.85492175 | 0.83073128 | 0.83371583 | 0.84201836 | 0.80115817 | 0.91460164 | 0.91051583 | 0.91478979 | 0.05152741 | 1070.0 |         682.77 |
|  160 |        15.62% | 0.74414304 | 0.75026649 | 0.85528841 | 0.83135672 | 0.83434206 | 0.84257856 | 0.80164090 | 0.91470812 | 0.91058939 | 0.91490096 | 0.05142610 | 1044.6 |         731.75 |
|  192 |        18.75% | 0.74452511 | 0.75072188 | 0.85558361 | 0.83186227 | 0.83483345 | 0.84300979 | 0.80202284 | 0.91486461 | 0.91066769 | 0.91501000 | 0.05134845 | 1026.9 |         775.91 |
|  384 |        37.50% | 0.74601199 | 0.75247565 | 0.85669741 | 0.83404410 | 0.83688775 | 0.84484813 | 0.80358542 | 0.91537291 | 0.91094895 | 0.91543099 | 0.05101320 |  966.0 |         753.79 |
| 1024 |       100.00% | 0.74676237 | 0.75333700 | 0.85733666 | 0.83501011 | 0.83784125 | 0.84571123 | 0.80433039 | 0.91568351 | 0.91123855 | 0.91579780 | 0.05078294 |  938.6 |         795.63 |


Stats:
```
epoch=051 train_final_bce=0.0253 train_final_iou=0.0671 train_final_ssim=0.2236 train_localized_bce=0.1239 train_localized_ssim=0.2339 train_refinement_loss=0.2409 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2473 train_final_global_loss=0.1148 train_final_loss=0.2352 train_refinement_region_fraction=0.1785 train_ssim_region_fraction=0.2953 train_gate64_mean=0.7700 train_gate128_mean=0.8200 train_gate256_mean=0.6510 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0674 utility=0.9746 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0534 utility_contribution=0.1949 sampled_rho=0.2049 exploration=128.0 sampled_positive_capture=0.7019
epoch=051 eval_loss=2.3796 eval_iou=0.7623 eval_dice=0.8651 eval_gate64_mean=0.7608 eval_gate128_mean=0.8176 eval_gate256_mean=0.6631 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3482, 0.0504, 0.0039)  128=(0.1951, 0.0476, 0.0009)  256=(0.7387, 0.1431, 0.0169)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.3766, 0.0768, 0.0078)  128=(0.2311, 0.0647, 0.0007)  256=(0.5786, 0.1689, 0.0270)
IoU32: 0.6169  IoU64: 0.6904  IoU128: 0.7253  IoU256: 0.7572  IoUfinal: 0.7623
Recovery 32->64: 0.3772  64->128: 0.3165  128->256: 0.2441  256->final: 0.0457
```

Epoch 66 (TE1):
```
mIoU:     0.67743042
mIoU@0.5: 0.68195547
S-measure: 0.82401725
F-measure (adaptive/mean/max): 0.75349533 / 0.76253023 / 0.77051023
Weighted F-measure: 0.72495971
E-measure (adaptive/mean/max): 0.85937531 / 0.86000977 / 0.86400080
MAE:      0.06164966
HCE:      141.9
```

Epoch 66 (TE1-4):
```
mIoU:     0.74578882
mIoU@0.5: 0.75182636
S-measure: 0.85718899
F-measure (adaptive/mean/max): 0.82117703 / 0.82419058 / 0.83339478
Weighted F-measure: 0.79544366
E-measure (adaptive/mean/max): 0.90768851 / 0.90596033 / 0.91047694
MAE:      0.05145077
HCE:      922.7
```

Stats:
```
epoch=066 train_final_bce=0.0243 train_final_iou=0.0621 train_final_ssim=0.2213 train_localized_bce=0.1176 train_localized_ssim=0.2248 train_refinement_loss=0.2300 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2404 train_final_global_loss=0.1107 train_final_loss=0.2257 train_refinement_region_fraction=0.1789 train_ssim_region_fraction=0.2962 train_gate64_mean=0.7682 train_gate128_mean=0.8358 train_gate256_mean=0.6933 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0582 utility=1.0198 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0529 utility_contribution=0.2040 sampled_rho=0.2100 exploration=128.0 sampled_positive_capture=0.7050
epoch=066 eval_loss=2.3838 eval_iou=0.7627 eval_dice=0.8654 eval_gate64_mean=0.7579 eval_gate128_mean=0.8065 eval_gate256_mean=0.6474 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3455, 0.0482, 0.0025)  128=(0.1623, 0.0399, 0.0012)  256=(0.5498, 0.1286, 0.0198)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.3796, 0.0598, 0.0038)  128=(0.2387, 0.0519, 0.0006)  256=(0.6960, 0.1423, 0.0308)
IoU32: 0.6182  IoU64: 0.6909  IoU128: 0.7286  IoU256: 0.7573  IoUfinal: 0.7627
Recovery 32->64: 0.3722  64->128: 0.3052  128->256: 0.2297  256->final: 0.0434
```

Epoch 74 (TE1):
```
mIoU:     0.67212957
mIoU@0.5: 0.67669362
S-measure: 0.82017123
F-measure (adaptive/mean/max): 0.75525571 / 0.76441422 / 0.77196597
Weighted F-measure: 0.72429815
E-measure (adaptive/mean/max): 0.86111474 / 0.86141158 / 0.86522631
MAE:      0.06152151
HCE:      144.5
```

Epoch 74 (TE1-4):
```
mIoU:     0.74404199
mIoU@0.5: 0.74999595
S-measure: 0.85651452
F-measure (adaptive/mean/max): 0.82674767 / 0.82972296 / 0.83840020
Weighted F-measure: 0.79880613
E-measure (adaptive/mean/max): 0.91067707 / 0.90827337 / 0.91252592
MAE:      0.05096392
HCE:      951.3
```

Stats:
```
epoch=074 train_final_bce=0.0223 train_final_iou=0.0594 train_final_ssim=0.2202 train_localized_bce=0.1079 train_localized_ssim=0.2217 train_refinement_loss=0.2188 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2301 train_final_global_loss=0.1070 train_final_loss=0.2164 train_refinement_region_fraction=0.1784 train_ssim_region_fraction=0.2959 train_gate64_mean=0.7490 train_gate128_mean=0.8558 train_gate256_mean=0.6970 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0570 utility=1.0076 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0529 utility_contribution=0.2015 sampled_rho=0.2171 exploration=128.0 sampled_positive_capture=0.7176
epoch=074 eval_loss=2.4760 eval_iou=0.7650 eval_dice=0.8668 eval_gate64_mean=0.7479 eval_gate128_mean=0.8484 eval_gate256_mean=0.6900 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3846, 0.0621, 0.0022)  128=(0.1418, 0.0390, 0.0015)  256=(0.5314, 0.1155, 0.0202)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.3921, 0.0767, 0.0037)  128=(0.1840, 0.0433, 0.0006)  256=(0.5105, 0.1760, 0.0320)
IoU32: 0.6222  IoU64: 0.6936  IoU128: 0.7304  IoU256: 0.7602  IoUfinal: 0.7650
Recovery 32->64: 0.3578  64->128: 0.3017  128->256: 0.2313  256->final: 0.0366
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.73887528 | 0.74354502 | 0.85081222 | 0.81967734 | 0.82174046 | 0.83095366 | 0.79219823 | 0.90954820 | 0.90709419 | 0.91160114 | 0.05184210 | 1335.7 |         627.59 |
|   48 |         4.69% | 0.74253580 | 0.74791320 | 0.85369218 | 0.82241292 | 0.82493509 | 0.83393270 | 0.79525815 | 0.91025730 | 0.90769069 | 0.91208666 | 0.05126224 | 1165.8 |         613.96 |
|   64 |         6.25% | 0.74302872 | 0.74851024 | 0.85405954 | 0.82276158 | 0.82536419 | 0.83433343 | 0.79566026 | 0.91034043 | 0.90778584 | 0.91218599 | 0.05117529 | 1133.9 |         696.06 |
|   80 |         7.81% | 0.74337419 | 0.74893286 | 0.85433542 | 0.82307952 | 0.82570014 | 0.83464216 | 0.79595567 | 0.91045322 | 0.90786255 | 0.91225695 | 0.05110803 | 1109.0 |         724.54 |
|   96 |         9.38% | 0.74369351 | 0.74931243 | 0.85456838 | 0.82337207 | 0.82599634 | 0.83491069 | 0.79622514 | 0.91055433 | 0.90793279 | 0.91232548 | 0.05104516 | 1087.9 |         707.77 |
|  112 |        10.94% | 0.74403417 | 0.74971684 | 0.85483051 | 0.82369507 | 0.82631286 | 0.83519504 | 0.79650800 | 0.91064059 | 0.90799664 | 0.91238908 | 0.05098621 | 1068.9 |         705.73 |
|  128 |        12.50% | 0.74433047 | 0.75007066 | 0.85504210 | 0.82399630 | 0.82662035 | 0.83546861 | 0.79677202 | 0.91076171 | 0.90806942 | 0.91246082 | 0.05093059 | 1051.9 |         714.80 |
|  160 |        15.62% | 0.74488997 | 0.75072968 | 0.85553216 | 0.82446682 | 0.82711253 | 0.83590601 | 0.79721888 | 0.91090432 | 0.90817364 | 0.91256744 | 0.05084443 | 1023.8 |         687.67 |
|  192 |        18.75% | 0.74538072 | 0.75130905 | 0.85585846 | 0.82491588 | 0.82757975 | 0.83630162 | 0.79763263 | 0.91104172 | 0.90826719 | 0.91265540 | 0.05076740 | 1000.4 |         691.02 |
|  384 |        37.50% | 0.74775125 | 0.75407761 | 0.85757903 | 0.82729234 | 0.82987820 | 0.83830061 | 0.79955290 | 0.91178047 | 0.90889039 | 0.91328790 | 0.05035231 |  911.6 |         715.60 |
| 1024 |       100.00% | 0.74928288 | 0.75583560 | 0.85871220 | 0.82848057 | 0.83097148 | 0.83927861 | 0.80051036 | 0.91221717 | 0.90928770 | 0.91371740 | 0.05002069 |  859.3 |         738.48 |

### Delayed cosine LR and validation-loss diagnostics

Added a shared LambdaLR schedule to standard and DDP DIS5K training to isolate the
learning-rate experiment from structural-loss tuning. LR_DECAY_START_EPOCH=20 and
LR_MIN_FACTOR=0.1 keep epochs 0 through 20 at the base rate, then follow
`0.1 + 0.9 * (1 + cos(pi * (epoch - 20) / 79)) / 2` through epoch 99.
Epoch 20 is the continuous cosine boundary. Set LR_DECAY_START_EPOCH=None for
constant LR. Each group uses its own original rate, retaining the 20:1 ratio.
The scheduler advances once after validation and epoch logging, before checkpoint
saving. Checkpoints retain the next epoch's optimizer LR, scheduler state, and
effective schedule configuration (including the original total epoch count).
Legacy checkpoints without scheduler metadata use the configured schedule at their
absolute next epoch, taking the saved group LR as the original LR when initial_lr
is absent. Encoder unfreezing keeps the same optimizer and scheduler.

CSV adds lr_multiplier, lr_decay_start_epoch (-1 for constant mode), and
lr_min_factor alongside lr_decoder and lr_encoder. Validation now retains
eval_final_bce, eval_final_iou, eval_final_ssim, eval_final_global_loss,
eval_localized_bce, eval_localized_ssim, eval_refinement_loss, region fractions,
eval_final_loss, eval_side_0 through eval_side_3 (P32/P64/P128/P256),
eval_router, and eval_total. Explicit eval_refinement_contribution,
eval_side_{0..3}_contribution, and eval_router_contribution expose the aggregation:
`eval_loss = eval_final_global_loss + eval_refinement_contribution
+ sum(eval_side_i_contribution) + eval_router_contribution
+ eval_auxiliary_refinement_contribution`. eval_final_loss remains the existing
global-plus-primary-refinement subtotal; eval_total duplicates eval_loss.
All validation means retain the existing equal-per-batch averaging.
Auxiliary exploration/refinement and sampled utility supervision are training-only
under the existing evaluation forward, so their validation diagnostics remain zero,
not estimates from another pass. No loss weights, architecture, augmentation,
routing, refinement, or validation forward behavior changed.

Added CPU tests for schedule boundaries, ratios, unfreezing, constant mode, legacy
and scheduled resume, plus synthetic training/validation loss aggregation and
prediction/gradient preservation. No full training run was started.

Verification: all 8 targeted unittest cases passed (3 new scheduler/smoke, 2 existing
refinement-loss, 3 existing CSV logger). Python compilation and git diff --check
passed. Tests used synthetic CPU inputs; multi-GPU execution and a real DIS5K
training run were not performed. The environment has no pytest, so verification
used the repository tests via unittest.

Results:

Epoch 36 (TE1):
```
mIoU:     0.67864173
mIoU@0.5: 0.68323580
S-measure: 0.82462918
F-measure (adaptive/mean/max): 0.76353438 / 0.77310892 / 0.78072637
Weighted F-measure: 0.73293175
E-measure (adaptive/mean/max): 0.86635218 / 0.86646876 / 0.87017293
MAE:      0.06022504
HCE:      154.5
```

Epoch 36 (TE1-4):
```
mIoU:     0.74368247
mIoU@0.5: 0.74956914
S-measure: 0.85693791
F-measure (adaptive/mean/max): 0.83100148 / 0.83397155 / 0.84226279
Weighted F-measure: 0.80154555
E-measure (adaptive/mean/max): 0.91282512 / 0.90998461 / 0.91427687
MAE:      0.05089281
HCE:      1009.2
```

Stats:
```
epoch=036 train_final_bce=0.0287 train_final_iou=0.0749 train_final_ssim=0.2268 train_localized_bce=0.1407 train_localized_ssim=0.2423 train_refinement_loss=0.2618 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2648 train_final_global_loss=0.1229 train_final_loss=0.2538 train_refinement_region_fraction=0.1789 train_ssim_region_fraction=0.2937 train_gate64_mean=0.7586 train_gate128_mean=0.7755 train_gate256_mean=0.6451 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0841 utility=1.0365 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0542 utility_contribution=0.2073 sampled_rho=0.1896 exploration=128.0 sampled_positive_capture=0.6948
epoch=036 eval_loss=2.3011 eval_iou=0.7584 eval_dice=0.8626 eval_gate64_mean=0.7566 eval_gate128_mean=0.7717 eval_gate256_mean=0.6190 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3734, 0.0608, 0.0053)  128=(0.2843, 0.0585, 0.0025)  256=(0.7628, 0.1356, 0.0126)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4006, 0.0627, 0.0041)  128=(0.3192, 0.0794, 0.0023)  256=(0.7565, 0.2192, 0.0219)
IoU32: 0.6077  IoU64: 0.6823  IoU128: 0.7224  IoU256: 0.7541  IoUfinal: 0.7584
Recovery 32->64: 0.3760  64->128: 0.3267  128->256: 0.2509  256->final: 0.0355
```

Epoch 53 (TE1):
```
mIoU:     0.67671615
mIoU@0.5: 0.68146867
S-measure: 0.82345669
F-measure (adaptive/mean/max): 0.75612449 / 0.76558168 / 0.77318945
Weighted F-measure: 0.72659825
E-measure (adaptive/mean/max): 0.86061591 / 0.86187921 / 0.86596969
MAE:      0.06080688
HCE:      145.8
```

Epoch 53 (TE1-4):
```
mIoU:     0.74641452
mIoU@0.5: 0.75252768
S-measure: 0.85846704
F-measure (adaptive/mean/max): 0.82940673 / 0.83225730 / 0.84049539
Weighted F-measure: 0.80120265
E-measure (adaptive/mean/max): 0.91102720 / 0.90898524 / 0.91329033
MAE:      0.05042648
HCE:      963.0
```

Stats:
```
epoch=053 train_final_bce=0.0229 train_final_iou=0.0629 train_final_ssim=0.2216 train_localized_bce=0.1134 train_localized_ssim=0.2262 train_refinement_loss=0.2265 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2362 train_final_global_loss=0.1097 train_final_loss=0.2229 train_refinement_region_fraction=0.1784 train_ssim_region_fraction=0.2973 train_gate64_mean=0.7737 train_gate128_mean=0.7940 train_gate256_mean=0.6923 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=1.0426 utility=1.0002 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0521 utility_contribution=0.2000 sampled_rho=0.2122 exploration=128.0 sampled_positive_capture=0.7057
epoch=053 eval_loss=2.4631 eval_iou=0.7615 eval_dice=0.8646 eval_gate64_mean=0.7524 eval_gate128_mean=0.7794 eval_gate256_mean=0.6617 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3439, 0.0390, 0.0021)  128=(0.2388, 0.0491, 0.0010)  256=(0.5608, 0.1159, 0.0146)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4000, 0.0622, 0.0046)  128=(0.2753, 0.0585, 0.0004)  256=(0.5707, 0.1920, 0.0252)
IoU32: 0.6149  IoU64: 0.6856  IoU128: 0.7251  IoU256: 0.7562  IoUfinal: 0.7615
Recovery 32->64: 0.3740  64->128: 0.3191  128->256: 0.2392  256->final: 0.0425
```

Per-K times include cache reads and metrics, not independent inference.
|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.73243239 | 0.73704024 | 0.84661310 | 0.81544617 | 0.81704883 | 0.82525679 | 0.78618056 | 0.90868838 | 0.90643926 | 0.91066113 | 0.05220484 | 1346.5 |         697.94 |
|   48 |         4.69% | 0.73646632 | 0.74185961 | 0.84985720 | 0.81822058 | 0.82032960 | 0.82843809 | 0.78949026 | 0.90935354 | 0.90725860 | 0.91157523 | 0.05159965 | 1180.4 |         698.35 |
|   64 |         6.25% | 0.73712711 | 0.74264905 | 0.85034229 | 0.81872006 | 0.82088824 | 0.82898749 | 0.79003482 | 0.90948650 | 0.90740298 | 0.91174357 | 0.05148532 | 1147.1 |         657.67 |
|   80 |         7.81% | 0.73765342 | 0.74327647 | 0.85089877 | 0.81913464 | 0.82133606 | 0.82943098 | 0.79046886 | 0.90959070 | 0.90751449 | 0.91187082 | 0.05139214 | 1119.7 |         607.42 |
|   96 |         9.38% | 0.73803211 | 0.74373062 | 0.85118992 | 0.81945190 | 0.82167269 | 0.82976702 | 0.79078155 | 0.90968722 | 0.90761360 | 0.91198486 | 0.05132008 | 1098.6 |         606.53 |
|  112 |        10.94% | 0.73838815 | 0.74415313 | 0.85145346 | 0.81975510 | 0.82198726 | 0.83007949 | 0.79107794 | 0.90976890 | 0.90769000 | 0.91207402 | 0.05125430 | 1078.5 |         605.61 |
|  128 |        12.50% | 0.73870049 | 0.74452726 | 0.85168951 | 0.81999929 | 0.82225795 | 0.83035141 | 0.79133312 | 0.90983634 | 0.90776091 | 0.91215562 | 0.05119822 | 1061.9 |         607.98 |
|  160 |        15.62% | 0.73925501 | 0.74518009 | 0.85208819 | 0.82052782 | 0.82280114 | 0.83089056 | 0.79182075 | 0.90995999 | 0.90787624 | 0.91228971 | 0.05109588 | 1033.5 |         616.22 |
|  192 |        18.75% | 0.73972576 | 0.74573027 | 0.85244640 | 0.82099002 | 0.82324580 | 0.83132930 | 0.79222871 | 0.91006839 | 0.90796065 | 0.91239003 | 0.05101359 | 1011.6 |         608.46 |
|  384 |        37.50% | 0.74184159 | 0.74818143 | 0.85387960 | 0.82329425 | 0.82560803 | 0.83370206 | 0.79427273 | 0.91073540 | 0.90851667 | 0.91299138 | 0.05059804 |  945.2 |         618.66 |
| 1024 |       100.00% | 0.74292442 | 0.74943393 | 0.85471236 | 0.82454185 | 0.82688066 | 0.83497762 | 0.79533555 | 0.91121832 | 0.90901154 | 0.91351597 | 0.05026700 |  912.3 |         617.47 |

Added an inference-only paired epoch-36/53 confidence diagnostic in
`analysis/confidence_diagnostic.py`. It reuses the checkpoint loader and shared
K=0/K=192 tile cache with 16-tile refinement chunks, checks checkpoint epochs and
architecture configuration, and streams CPU statistics for soft-target BCE,
errors, spatial regions, confident components, and fixed-temperature calibration.
Outputs include per-image and paired CSVs, additive JSON aggregates, and a
calibration plot. This initial implementation does not yet provide selected image
comparisons or source-resolution metrics, and its report documents preprocessing
differences instead of claiming equivalence to training validation.

Extended the confidence diagnostic with checkpoint hash/image-order provenance,
GPU peak-memory telemetry, compatible native CUDA convolutions, and resumable
model-grid caches. cuDNN could not execute the P128 depthwise convolution on this
machine; native CUDA passed both checkpoint smoke tests without changing weights,
resolution, or budgets. Added CPU-only source-resolution analysis, paired error
transition attribution, fixed-temperature calibration/reliability plots, and a
12-example comparison report generator. Source hard-mask IoU and source-logit BCE
use explicitly separate resize protocols. Confirmed that logged validation used
K=128 and BF16, so the requested FP32 K=192 inference results must not be described
as numerically equivalent. Numerical tests check extreme-logit soft-target BCE,
calibration bin accounting, paired loss attribution, and cached-budget inference.

Completed both full 470-image DIS-VD checkpoint passes and CPU source-resolution
analysis. At K=192, epoch 53 reduced error pixels by 3.04% and improved mean image
IoU (0.745786 to 0.749203), but increased BCE by 10.65% (0.258928 to 0.286511).
Persistently incorrect pixels contributed +0.027771 mean BCE change, explaining
the net +0.027583 rise after new errors, corrections, and persistently correct
pixels were accounted for. Interior regions contributed 80.39% of epoch-53 BCE;
high-confidence errors were 53.78% FP and 46.22% FN. The top ten regressions
accounted for 68.39% of the net increase, although excluding them still left a
positive mean change. Fixed T=3 reduced epoch-53 BCE by 47.45% without changing
any tested hard masks. Source-resolution and K=0 results agreed in direction.
Reviewed twelve examples showing broad subject/surface failures alongside
boundary-heavy counterexamples. Saved paired CSVs, aggregates, calibration plots,
comparisons, detailed REPORT.md, and concise FINDINGS.md under
`analysis/confidence_36_53`. Peak PyTorch allocation/reservation stayed below
635/1111 MiB. No conclusions were drawn about unavailable later checkpoints.

As some additional context, `SIDE_ERROR_WEIGHT = 3.0` makes later decoder stages focus 
on pixels the previous stage got wrong. The pixel weight is 1 + 3 × previous-stage error, 
ranging from 1× to 4×, applied to side-output BCE and soft IoU. It’s normalized, so it 
redistributes emphasis rather than multiplying the entire loss by three. The tradeoff: 
it can also emphasize ambiguous or incorrectly annotated pixels.

Router loss backpropagates into the shared semantic features; they are not detached. The 
head receives `self.router(finest)` directly in `model.py:666`, so both boundary 
and active utility supervision can update the decoder and any unfrozen encoder layers.

The utility targets and coarse-logit uncertainty term are detached. That prevents gradients 
through those calculations, but does not isolate the shared features from router loss.

### Disconnect Router Loss

Implemented an analysis-only gradient-interference diagnostic using the real
weighted final, localized refinement, side-output, boundary-router, and
utility-router objectives at 1024 resolution and primary/auxiliary budgets
128/128. Checkpointed primary corrections in 8-tile chunks without changing tile
selection or loss semantics. The smoke test passed on epochs 36 and 53, with
peak allocation/reservation around 2,627/3,202 MiB. Selected decoder activation and
parameter gradients are measured with autograd.grad; encoder backward graphs
are omitted and no optimizer or parameter update occurs. Auxiliary refinement's
existing detached shared-decoder paths remain unchanged. Tests verify correction
and gradient parity for chunked checkpointing, loss decomposition is checked
against train.compute_loss, and model/checkpoint hashes guard against updates.
Started an eight-image sample selected reproducibly across dense-BCE difficulty
quartiles of a seeded 32-image scout on the available standard DIS-TR split;
the original logged DIS-TR2 directory is unavailable locally.

Completed the eight-image gradient sample at both epochs, with no missing,
nonfinite, or near-zero measured comparisons and unchanged model/buffer/checkpoint
hashes. Weighted router/segmentation activation norm ratios were generally above
one, but P256 cosines stayed within +/-0.05 on every image. P32 activation
opposition occurred on 3/8 images at epoch 36 and 2/8 at epoch 53. Selected P32
attention QKV parameter opposition occurred on 4/8 and 5/8; median norm ratio
rose from 0.89 to 2.43 and median signed projection changed from +0.0038 to
-0.2589. Utility supervision dominated opposing parameter pressure while boundary
supervision partly offset it. Side losses aligned positively with the independent
final objective at every activation tap, but had selected QKV parameter conflicts
at epoch 53, including a case where router pressure aligned with final loss and
opposed the combined final-plus-side objective. Therefore the evidence supports
a controlled detachment ablation as a hypothesis test, not a causal conclusion
or a guarantee of improvement. No detachment or training run was implemented.
Saved 1,056 comparisons, aggregates, sampling provenance, smoke results, plots,
methods, and findings in `analysis/gradient_interference`. Peak allocation and
reservation were 2,626/3,202 MiB. Encoder-internal gradients and optimizer
preconditioning were not measured.

Added configurable router-gradient isolation for the next DIS5K ablation because
utility supervision showed opposing pressure in selected P32 attention gradients.
`train.ROUTER_GRADIENT_MODE` defaults to `utility_detached`; `full` preserves the
existing shared-feature gradients and `all_detached` isolates both router losses.
Training and DDP pass the mode explicitly. Original router logits still drive
predictions and tile selection. Isolated losses use a second evaluation of only
the deterministic router head on detached finest features with shared parameters,
so both components retain normal head gradients without repeating the decoder.
Segmentation/refinement feature paths, loss formulas, weights, utility targets,
20/80 mixture, optimizer, schedule, and tile budgets are unchanged. No architecture
or state-dictionary fields were added. The mode is logged and saved as separate
checkpoint metadata; the current configured mode controls resumed ablations.
Default model calls and inference retain full-mode behavior without extra head
computation under no_grad. Small tests verify per-component feature/parameter
gradient isolation, unchanged router-head and segmentation/refinement gradients,
identical predictions/selections/auxiliary outputs/RNG state, compiled eager
forward compatibility, and checkpoint loading. No training run was started.
The targeted CPU regression suite passed all 23 tests, including the four new
isolation tests and existing routing, auxiliary-refinement, training-loss, and
tile-budget tests. Compiled coverage uses the eager backend with fullgraph=True;
no GPU/DDP training run was performed. Isolated modes add one router-head forward
pass, while full mode and no_grad inference avoid that extra computation.

Results: 

Epoch 50 (TE1-4):
```
mIoU:     0.74956363
mIoU@0.5: 0.75534407
S-measure: 0.85929343
F-measure (adaptive/mean/max): 0.82757969 / 0.83151612 / 0.84180422
Weighted F-measure: 0.80281889
E-measure (adaptive/mean/max): 0.91186853 / 0.90998662 / 0.91445920
MAE:      0.05002777
HCE:      1068.6
```

Stats:
```
epoch=050 train_final_bce=0.0250 train_final_iou=0.0658 train_final_ssim=0.2244 train_localized_bce=0.1320 train_localized_ssim=0.2357 train_refinement_loss=0.2498 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2470 train_final_global_loss=0.1141 train_final_loss=0.2390 train_refinement_region_fraction=0.1731 train_ssim_region_fraction=0.2656 train_gate64_mean=0.7732 train_gate128_mean=0.5833 train_gate256_mean=0.9995 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.4370 utility=2.2174 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0219 utility_contribution=0.4435 sampled_rho=0.1665 exploration=128.0 sampled_positive_capture=0.8143
epoch=050 eval_loss=4.0477 eval_iou=0.7677 eval_dice=0.8686 eval_gate64_mean=0.7309 eval_gate128_mean=0.5576 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3576, 0.0491, 0.0027)  128=(0.9809, 0.2126, 0.0213)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4574, 0.0932, 0.0096)  128=(0.9904, 0.3014, 0.0310)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6123  IoU64: 0.6905  IoU128: 0.7367  IoU256: 0.7636  IoUfinal: 0.7677
Recovery 32->64: 0.3977  64->128: 0.3525  128->256: 0.2509  256->final: 0.0525
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74291439 | 0.74759606 | 0.85182771 | 0.81652612 | 0.81971628 | 0.83064224 | 0.79353486 | 0.91067776 | 0.90896792 | 0.91430713 | 0.05251671 | 1384.7 |         605.87 |
|   48 |         4.69% | 0.74559402 | 0.75058657 | 0.85346742 | 0.81885218 | 0.82235845 | 0.83326125 | 0.79598319 | 0.91154685 | 0.90964539 | 0.91477543 | 0.05203279 | 1316.8 |         692.65 |
|   64 |         6.25% | 0.74629139 | 0.75138295 | 0.85390709 | 0.81944588 | 0.82304074 | 0.83387804 | 0.79660128 | 0.91173141 | 0.90980876 | 0.91487927 | 0.05192000 | 1293.6 |         772.85 |
|   80 |         7.81% | 0.74687154 | 0.75205120 | 0.85430057 | 0.81997331 | 0.82361417 | 0.83440232 | 0.79711307 | 0.91189060 | 0.90997638 | 0.91501460 | 0.05181327 | 1272.1 |         780.59 |
|   96 |         9.38% | 0.74738996 | 0.75265595 | 0.85466631 | 0.82044564 | 0.82412626 | 0.83486879 | 0.79756357 | 0.91204546 | 0.91013262 | 0.91514451 | 0.05171432 | 1251.5 |         837.74 |
|  112 |        10.94% | 0.74787912 | 0.75322637 | 0.85505556 | 0.82088681 | 0.82458703 | 0.83527606 | 0.79797379 | 0.91218137 | 0.91026829 | 0.91525586 | 0.05162071 | 1230.5 |         777.71 |
|  128 |        12.50% | 0.74833151 | 0.75375667 | 0.85541544 | 0.82134461 | 0.82503347 | 0.83565741 | 0.79837083 | 0.91231799 | 0.91040813 | 0.91536659 | 0.05153852 | 1210.9 |         717.72 |
|  160 |        15.62% | 0.74911725 | 0.75468150 | 0.85597756 | 0.82208782 | 0.82580039 | 0.83629991 | 0.79903707 | 0.91254295 | 0.91064413 | 0.91554988 | 0.05138802 | 1176.1 |         732.26 |
|  192 |        18.75% | 0.74978554 | 0.75547334 | 0.85651779 | 0.82274950 | 0.82646435 | 0.83683007 | 0.79959398 | 0.91274014 | 0.91084978 | 0.91571353 | 0.05125156 | 1142.9 |         708.07 |
|  384 |        37.50% | 0.75194939 | 0.75806192 | 0.85820594 | 0.82514717 | 0.82868701 | 0.83845925 | 0.80137620 | 0.91355465 | 0.91159267 | 0.91630942 | 0.05072352 | 1019.2 |         734.26 |
| 1024 |       100.00% | 0.75267586 | 0.75893514 | 0.85880620 | 0.82597672 | 0.82945830 | 0.83897069 | 0.80197183 | 0.91386566 | 0.91188885 | 0.91654825 | 0.05048772 |  974.9 |         636.64 |

Epoch 64 (TE1):
```
mIoU:     0.69603767
mIoU@0.5: 0.70093065
S-measure: 0.83652668
F-measure (adaptive/mean/max): 0.77585958 / 0.78639621 / 0.79486546
Weighted F-measure: 0.74881256
E-measure (adaptive/mean/max): 0.87430713 / 0.87442643 / 0.87816103
MAE:      0.05444277
HCE:      147.6
```

Epoch 64 (TE1-4):
```
mIoU:     0.75090360
mIoU@0.5: 0.75688627
S-measure: 0.86161699
F-measure (adaptive/mean/max): 0.83438012 / 0.83831688 / 0.84801043
Weighted F-measure: 0.80780102
E-measure (adaptive/mean/max): 0.91327706 / 0.91091808 / 0.91520525
MAE:      0.04938475
HCE:      1051.5
```

Stats:
```
epoch=064 train_final_bce=0.0228 train_final_iou=0.0598 train_final_ssim=0.2215 train_localized_bce=0.1201 train_localized_ssim=0.2249 train_refinement_loss=0.2326 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2354 train_final_global_loss=0.1080 train_final_loss=0.2243 train_refinement_region_fraction=0.1710 train_ssim_region_fraction=0.2618 train_gate64_mean=0.7499 train_gate128_mean=0.5800 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.4713 utility=2.6683 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0236 utility_contribution=0.5337 sampled_rho=0.1989 exploration=128.0 sampled_positive_capture=0.8379
epoch=064 eval_loss=4.6656 eval_iou=0.7681 eval_dice=0.8688 eval_gate64_mean=0.7357 eval_gate128_mean=0.5647 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4135, 0.0590, 0.0036)  128=(0.9702, 0.2448, 0.0188)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4428, 0.0882, 0.0084)  128=(0.9366, 0.3334, 0.0334)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6165  IoU64: 0.6916  IoU128: 0.7355  IoU256: 0.7642  IoUfinal: 0.7681
Recovery 32->64: 0.3880  64->128: 0.3560  128->256: 0.2600  256->final: 0.0580
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74467260 | 0.74962275 | 0.85346395 | 0.82441163 | 0.82771527 | 0.83805883 | 0.79936975 | 0.91456110 | 0.91246941 | 0.91710182 | 0.05182626 | 1348.2 |         716.98 |
|   48 |         4.69% | 0.74695948 | 0.75223745 | 0.85497076 | 0.82686055 | 0.83058610 | 0.84098458 | 0.80188779 | 0.91538364 | 0.91312424 | 0.91766745 | 0.05139383 | 1281.1 |         692.20 |
|   64 |         6.25% | 0.74751803 | 0.75289656 | 0.85533837 | 0.82737413 | 0.83117352 | 0.84155065 | 0.80239946 | 0.91556140 | 0.91325807 | 0.91778736 | 0.05128366 | 1258.7 |         693.02 |
|   80 |         7.81% | 0.74797934 | 0.75344387 | 0.85567494 | 0.82783314 | 0.83167131 | 0.84200834 | 0.80282619 | 0.91570197 | 0.91336214 | 0.91787259 | 0.05119836 | 1235.9 |         741.36 |
|   96 |         9.38% | 0.74848900 | 0.75404310 | 0.85600390 | 0.82831351 | 0.83219165 | 0.84247474 | 0.80328650 | 0.91579099 | 0.91345732 | 0.91795594 | 0.05110896 | 1214.4 |         665.12 |
|  112 |        10.94% | 0.74891709 | 0.75455091 | 0.85636909 | 0.82867388 | 0.83261761 | 0.84285075 | 0.80366833 | 0.91591121 | 0.91358287 | 0.91806897 | 0.05103328 | 1195.6 |         688.58 |
|  128 |        12.50% | 0.74931774 | 0.75503147 | 0.85670552 | 0.82904807 | 0.83302134 | 0.84320465 | 0.80402803 | 0.91600179 | 0.91367139 | 0.91815668 | 0.05096131 | 1177.4 |         776.51 |
|  160 |        15.62% | 0.75012124 | 0.75597357 | 0.85726357 | 0.82979383 | 0.83379699 | 0.84390636 | 0.80471562 | 0.91620906 | 0.91386214 | 0.91835379 | 0.05081628 | 1142.9 |         766.54 |
|  192 |        18.75% | 0.75078743 | 0.75675600 | 0.85779747 | 0.83041957 | 0.83444394 | 0.84445422 | 0.80529207 | 0.91638598 | 0.91404933 | 0.91855320 | 0.05069142 | 1114.0 |         769.84 |
|  384 |        37.50% | 0.75296687 | 0.75935825 | 0.85946125 | 0.83272819 | 0.83659747 | 0.84616844 | 0.80708850 | 0.91705495 | 0.91460732 | 0.91914633 | 0.05019504 |  991.6 |         779.31 |
| 1024 |       100.00% | 0.75381765 | 0.76038915 | 0.86016187 | 0.83367219 | 0.83748177 | 0.84683101 | 0.80779278 | 0.91736892 | 0.91485884 | 0.91940487 | 0.04995003 |  942.5 |         787.73 |

Epoch 65 (TE1):
```
mIoU:     0.69420059
mIoU@0.5: 0.69897393
S-measure: 0.83345402
F-measure (adaptive/mean/max): 0.77395264 / 0.78346976 / 0.79085444
Weighted F-measure: 0.74605665
E-measure (adaptive/mean/max): 0.87345905 / 0.87281131 / 0.87635439
MAE:      0.05600983
HCE:      148.4
```

Epoch 65 (TE1-4):
```
mIoU:     0.75206160
mIoU@0.5: 0.75817463
S-measure: 0.86150722
F-measure (adaptive/mean/max): 0.83432711 / 0.83738726 / 0.84558856
Weighted F-measure: 0.80695841
E-measure (adaptive/mean/max): 0.91390834 / 0.91107119 / 0.91540045
MAE:      0.04944636
HCE:      1025.0
```

Stats:
```
epoch=065 train_final_bce=0.0216 train_final_iou=0.0583 train_final_ssim=0.2211 train_localized_bce=0.1156 train_localized_ssim=0.2228 train_refinement_loss=0.2270 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2313 train_final_global_loss=0.1061 train_final_loss=0.2196 train_refinement_region_fraction=0.1705 train_ssim_region_fraction=0.2602 train_gate64_mean=0.7581 train_gate128_mean=0.5980 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.4633 utility=2.8883 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0232 utility_contribution=0.5777 sampled_rho=0.2024 exploration=128.0 sampled_positive_capture=0.8414
epoch=065 eval_loss=3.2844 eval_iou=0.7735 eval_dice=0.8723 eval_gate64_mean=0.7264 eval_gate128_mean=0.5640 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3906, 0.0521, 0.0028)  128=(0.9274, 0.2380, 0.0188)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4654, 0.0922, 0.0092)  128=(0.8950, 0.3484, 0.0440)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6226  IoU64: 0.6969  IoU128: 0.7407  IoU256: 0.7686  IoUfinal: 0.7735
Recovery 32->64: 0.4033  64->128: 0.3430  128->256: 0.2560  256->final: 0.0650
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74655268 | 0.75139862 | 0.85551945 | 0.82681583 | 0.82876129 | 0.83670675 | 0.80005299 | 0.91611073 | 0.91322682 | 0.91735141 | 0.05089040 | 1363.5 |         610.20 |
|   48 |         4.69% | 0.75009341 | 0.75543134 | 0.85756726 | 0.82876450 | 0.83139302 | 0.83948325 | 0.80279451 | 0.91683772 | 0.91377693 | 0.91797351 | 0.05045333 | 1266.3 |         609.18 |
|   64 |         6.25% | 0.75084817 | 0.75631885 | 0.85808504 | 0.82923277 | 0.83193589 | 0.84004851 | 0.80335320 | 0.91694890 | 0.91388896 | 0.91811217 | 0.05034590 | 1233.1 |         608.11 |
|   80 |         7.81% | 0.75149882 | 0.75708049 | 0.85850021 | 0.82963976 | 0.83238505 | 0.84052385 | 0.80383098 | 0.91703419 | 0.91400770 | 0.91825530 | 0.05024333 | 1205.3 |         609.21 |
|   96 |         9.38% | 0.75204694 | 0.75772693 | 0.85886383 | 0.82999492 | 0.83278941 | 0.84093066 | 0.80425070 | 0.91712325 | 0.91410850 | 0.91837598 | 0.05016250 | 1180.8 |         606.19 |
|  112 |        10.94% | 0.75248175 | 0.75824106 | 0.85912928 | 0.83029399 | 0.83309928 | 0.84124419 | 0.80456720 | 0.91719923 | 0.91417805 | 0.91846266 | 0.05009173 | 1158.8 |         607.02 |
|  128 |        12.50% | 0.75290898 | 0.75874742 | 0.85942406 | 0.83056220 | 0.83339754 | 0.84155321 | 0.80488182 | 0.91726392 | 0.91425560 | 0.91855836 | 0.05001786 | 1138.7 |         606.18 |
|  160 |        15.62% | 0.75362541 | 0.75959559 | 0.85994761 | 0.83099453 | 0.83388175 | 0.84205825 | 0.80539148 | 0.91737061 | 0.91439610 | 0.91873129 | 0.04989835 | 1103.5 |         606.33 |
|  192 |        18.75% | 0.75419022 | 0.76025907 | 0.86033130 | 0.83136073 | 0.83427113 | 0.84246488 | 0.80579922 | 0.91747750 | 0.91453143 | 0.91889335 | 0.04979247 | 1073.9 |         606.09 |
|  384 |        37.50% | 0.75597731 | 0.76237708 | 0.86170723 | 0.83249271 | 0.83543926 | 0.84373024 | 0.80704955 | 0.91780864 | 0.91491570 | 0.91936619 | 0.04942919 |  968.2 |         605.51 |
| 1024 |       100.00% | 0.75664678 | 0.76318862 | 0.86216350 | 0.83289015 | 0.83587078 | 0.84420777 | 0.80749500 | 0.91794539 | 0.91504152 | 0.91952073 | 0.04929581 |  932.5 |         645.46 |

Epoch 86 (TE1):
```
mIoU:     0.68825017
mIoU@0.5: 0.69300023
S-measure: 0.83175062
F-measure (adaptive/mean/max): 0.76934135 / 0.77876375 / 0.78590916
Weighted F-measure: 0.74037908
E-measure (adaptive/mean/max): 0.86886442 / 0.86854268 / 0.87209270
MAE:      0.05652937
HCE:      149.3
```

Epoch 86 (TE1-4):
```
mIoU:     0.75042767
mIoU@0.5: 0.75654932
S-measure: 0.86181149
F-measure (adaptive/mean/max): 0.83497449 / 0.83777647 / 0.84554975
Weighted F-measure: 0.80637461
E-measure (adaptive/mean/max): 0.91315242 / 0.91022641 / 0.91466056
MAE:      0.04933904
HCE:      1024.2
```

Stats:
```
epoch=086 train_final_bce=0.0181 train_final_iou=0.0519 train_final_ssim=0.2176 train_localized_bce=0.0999 train_localized_ssim=0.2080 train_refinement_loss=0.2039 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2155 train_final_global_loss=0.0984 train_final_loss=0.2004 train_refinement_region_fraction=0.1669 train_ssim_region_fraction=0.2533 train_gate64_mean=0.7327 train_gate128_mean=0.6268 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.5233 utility=4.4904 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0262 utility_contribution=0.8981 sampled_rho=0.2445 exploration=128.0 sampled_positive_capture=0.8690
epoch=086 eval_loss=6.5531 eval_iou=0.7735 eval_dice=0.8723 eval_gate64_mean=0.6957 eval_gate128_mean=0.5836 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4700, 0.0525, 0.0018)  128=(0.5775, 0.3097, 0.0172)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5695, 0.1026, 0.0086)  128=(0.6349, 0.4062, 0.0370)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6219  IoU64: 0.6953  IoU128: 0.7396  IoU256: 0.7686  IoUfinal: 0.7735
Recovery 32->64: 0.3803  64->128: 0.3359  128->256: 0.2552  256->final: 0.0643
```

Epoch 90 (TE1):
```
mIoU:     0.68909511
mIoU@0.5: 0.69383788
S-measure: 0.83242241
F-measure (adaptive/mean/max): 0.77100485 / 0.77993032 / 0.78653961
Weighted F-measure: 0.74111471
E-measure (adaptive/mean/max): 0.86906782 / 0.86792808 / 0.87138616
MAE:      0.05686396
HCE:      155.9
```

Epoch 90 (TE1-4):
```
mIoU:     0.74885655
mIoU@0.5: 0.75482121
S-measure: 0.86096422
F-measure (adaptive/mean/max): 0.83645037 / 0.83867338 / 0.84567808
Weighted F-measure: 0.80607193
E-measure (adaptive/mean/max): 0.91333723 / 0.90940700 / 0.91423668
MAE:      0.04969126
HCE:      1065.4
```

Stats:
```
epoch=090 train_final_bce=0.0178 train_final_iou=0.0514 train_final_ssim=0.2173 train_localized_bce=0.0989 train_localized_ssim=0.2062 train_refinement_loss=0.2019 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2137 train_final_global_loss=0.0978 train_final_loss=0.1988 train_refinement_region_fraction=0.1664 train_ssim_region_fraction=0.2530 train_gate64_mean=0.7301 train_gate128_mean=0.6244 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.5471 utility=4.5824 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0274 utility_contribution=0.9165 sampled_rho=0.2515 exploration=128.0 sampled_positive_capture=0.8737
epoch=090 eval_loss=7.6613 eval_iou=0.7741 eval_dice=0.8727 eval_gate64_mean=0.7058 eval_gate128_mean=0.6076 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4858, 0.0513, 0.0014)  128=(0.5984, 0.3145, 0.0183)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5357, 0.0966, 0.0071)  128=(0.5749, 0.3823, 0.0337)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6240  IoU64: 0.6978  IoU128: 0.7422  IoU256: 0.7691  IoUfinal: 0.7741
Recovery 32->64: 0.3815  64->128: 0.3329  128->256: 0.2551  256->final: 0.0639
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74179836 | 0.74642601 | 0.85454516 | 0.83254457 | 0.83291362 | 0.83880647 | 0.80012343 | 0.91557586 | 0.91112490 | 0.91580905 | 0.05052691 | 1420.4 |         733.64 |
|   48 |         4.69% | 0.74631738 | 0.75142849 | 0.85681923 | 0.83330520 | 0.83443737 | 0.84070340 | 0.80271018 | 0.91625486 | 0.91193066 | 0.91655634 | 0.05016546 | 1323.2 |         733.81 |
|   64 |         6.25% | 0.74736047 | 0.75260845 | 0.85733516 | 0.83356601 | 0.83481941 | 0.84119697 | 0.80331801 | 0.91631395 | 0.91209136 | 0.91670487 | 0.05003768 | 1291.3 |         711.84 |
|   80 |         7.81% | 0.74828635 | 0.75365635 | 0.85790168 | 0.83375709 | 0.83516465 | 0.84164114 | 0.80386894 | 0.91642461 | 0.91223227 | 0.91683828 | 0.04992881 | 1264.8 |         723.51 |
|   96 |         9.38% | 0.74909435 | 0.75457818 | 0.85836771 | 0.83393403 | 0.83545465 | 0.84202158 | 0.80433837 | 0.91652106 | 0.91235655 | 0.91695188 | 0.04982544 | 1240.6 |         662.23 |
|  112 |        10.94% | 0.74984389 | 0.75542670 | 0.85877890 | 0.83409504 | 0.83574084 | 0.84239501 | 0.80478574 | 0.91661567 | 0.91248173 | 0.91707055 | 0.04973400 | 1217.9 |         614.03 |
|  128 |        12.50% | 0.75050096 | 0.75617030 | 0.85913589 | 0.83425293 | 0.83596904 | 0.84270441 | 0.80516227 | 0.91670736 | 0.91259898 | 0.91718184 | 0.04963713 | 1195.8 |         708.74 |
|  160 |        15.62% | 0.75155511 | 0.75737264 | 0.85974807 | 0.83448117 | 0.83634222 | 0.84321806 | 0.80576661 | 0.91683153 | 0.91278095 | 0.91735514 | 0.04948566 | 1158.2 |         709.57 |
|  192 |        18.75% | 0.75249344 | 0.75843761 | 0.86047483 | 0.83471649 | 0.83669067 | 0.84369025 | 0.80632080 | 0.91696035 | 0.91296990 | 0.91754293 | 0.04935470 | 1125.7 |         730.73 |
|  384 |        37.50% | 0.75556597 | 0.76196269 | 0.86232668 | 0.83554822 | 0.83774527 | 0.84519227 | 0.80804207 | 0.91729877 | 0.91348573 | 0.91805622 | 0.04883996 |  993.7 |         730.06 |
| 1024 |       100.00% | 0.75671772 | 0.76331282 | 0.86298192 | 0.83587696 | 0.83812249 | 0.84578446 | 0.80864818 | 0.91741789 | 0.91366081 | 0.91821655 | 0.04862850 |  943.7 |         739.24 |


### P256 confidence and utility divergence diagnostic

Added `analysis/p256_router_diagnostic.py` to identify the causes of rising validation
BCE and utility-router loss before changing production losses or architecture.
It preserves the production 1024px preprocessing, uses fixed content-hashed validation
and training subsets across epochs 50, 65, 86, 90 and the previous run's epoch 53,
and corrects all 1,024 candidate tiles in small chunks. The standalone analysis
separates dense K=0 from K=128/192, records gate logits and saturation, attributes
soft-target BCE versus confident hard-target errors, and compares real primary-only
and primary-plus-auxiliary utility sampling with all-candidate ranking measurements.
Frozen-score scale and crossed checkpoint-target controls distinguish pairwise-margin
effects from target drift. Forced P256 gates are explicitly out-of-distribution
interventions. Separate no-update router-head probes and the existing isolation
regressions check utility detachment while preserving segmentation/refinement paths.
A corrected one-validation/one-training-image smoke test passed on the GTX 1650 Ti
with approximately 703 MiB peak allocated memory before the full 24/8 subset started.
Two new accounting tests and all four existing router-isolation tests passed.
No production code, losses, routing policy, weights, or training runs were changed.

Completed all five checkpoint passes and the report in
`analysis/p256_confidence_utility`, with 832 per-image confidence rows, 163,840
per-candidate utility rows, ten full-resolution head-gradient probes, aggregate
CSVs, crossed score/target controls, and ggplot-style figures. Peak CUDA allocation
was 711 MiB and reservation was 1,436 MiB. All five checkpoint files and seven
production sources matched their recorded hashes after the diagnostic.

On the 24 validation images, K=128 BCE rose from 0.42754 at epoch 50 to 2.19564
at epoch 90, while mean hard IoU changed from 0.79372 to 0.78665 and 2.70% of
mask pixels changed. Hard-target errors with at least 99% confidence accounted
for 97.49% of late BCE; soft-target penalties were zero on this subset. One cable
image contributed 77.72% of late BCE and 94.71% of its net increase. Removing it
from both checkpoints left BCE 0.41303 versus 0.51056, so the large aggregate
explosion is predominantly an outlier effect with increasingly extreme errors.

The P256 gate preserves inherited P128 logits multiplicatively and leaves the
P256 delta additive. Gate logits and saturation increase sharply, but forcing
0.5 at epoch 90 reduced dense logit RMS only from 181.06 to 174.23 while lowering
dense IoU from 0.77643 to 0.63060. This does not support gate suppression as a fix.
All-candidate router score standard deviation rose from 58.79 to 157.87, dominated
by the detached absolute-P256-logit term rather than raw router logits. Crossed
targets and exact frozen-score scaling show that score-vector/margin drift has
a much larger loss effect than target changes on this validation subset.
Training uses primary-plus-auxiliary pairs while validation uses primary-only
pairs, making their absolute utility losses noncomparable. The logged primary
to auxiliary score gap widened from 8.81 to 22.33 between epochs 50 and 90 while
harmful primary tiles remained near 15%, despite better sampled ranking/capture.
The eight fixed augmented training images did not reproduce the full logged
utility-loss increase, and the local DIS-TR versus original DIS-TR2 identity
cannot be verified. These limits prevent a definitive full-training causal claim.
Utility gradients reached the router head and were exactly zero at the shared
feature leaf in every probe; boundary gradients reached both. Recommended a
controlled utility-score temperature experiment with actual routing unchanged,
not a production loss change or another training run in this diagnostic.


### Frozen routing scores and global clipping audit

Added `analysis/router_score_ablation.py` because large P256 confidence penalties
and router-head-only gradient probes do not establish better tile selection or
global clipping dominance. The diagnostic preregisters coefficients without GT,
separates an eight-image development sweep from sixteen final validation images,
and evaluates all five available checkpoints. It caches real full-resolution
refiner corrections and verifies exact production K=128/192 reconstruction before
comparing router-only, confidence-only, log1p, bounded tanh, and robust per-image
confidence scores. Final IoU, MAE, production HCE, positive-utility capture and
harmful selections are measured on actual selected correction canvases, with
K=0 and K=1024 controls. Positive temperatures are separate ranking-invariant
utility-margin controls. No production score formula is modified.

Added `analysis/global_clip_audit.py` with a read-only scalar norm observer for
existing `.grad` buffers and an optional context around an existing training
loop. It delegates unchanged to the original clipping function, without adding
backward graphs, gradient clones, or optimizer steps. Standalone full-objective
CPU probes use batch two, actual loss weights, encoder unfreezing, primary and
auxiliary budgets, and accumulation. Their FP32 arithmetic is explicitly separate
from the unavailable RTX bf16 training path. The smoke test allocated about
1,348 MiB on the GTX; the full CPU smoke backward used about 19.4 GiB host RSS.
Its epoch-50 router head contributed 11.1% of squared global norm and caused a
further 5.7% non-router gradient attenuation, rather than dominating that batch.
Six initial accounting, observer transparency, and routing-control tests passed.
Full fixed subsets are running without training or optimizer updates.

Completed the frozen-score audit across all 120 checkpoint/image pairs, saving
3,120 segmentation rows, 1,440 score-distribution rows, actual K=0/K=1024
controls, HCE, paired IoU intervals and checkpoint ranking stability. Production
K=128 and K=192 outputs matched bit-for-bit on every image. GTX peak allocated
and reserved memory were 1,349/2,182 MiB. None of log1p, bounded tanh8 or robust
normalization at the preregistered final coefficient improved mIoU in any of
the ten checkpoint/budget cells. Other coefficients remain development-only;
GT was never used to choose final coefficients. Smaller score spread and utility
loss did not imply better selected masks. Positive temperatures 2/4 preserved
all selected tiles and final IoU/MAE/HCE exactly while reducing utility loss.

Learned-router information was variable. At epoch 90, adding the router to the
confidence-only score improved K=128 IoU by 0.000743 and K=192 by 0.000362;
the previous-run epoch 53 had larger gains of 0.005435 and 0.004604. The epoch-50
router contribution reduced IoU on this fixed final subset. HCE and utility
capture did not always agree with IoU, reinforcing the need for real-mask metrics.

Four complete no-update CPU backwards at epochs 50 and 90 confirmed global
clipping coupling beyond the earlier head-only probes. Router squared-norm
fractions were 11.15%, 86.44%, 47.58%, and 99.46%. Relative to excluding the
head from the norm, non-router gradients retained 94.26%, 36.82%, 72.40%, and
7.36% of their magnitudes. In the strongest case the actual coefficient was
0.009622 versus 0.130731 without the head. Both encoder and decoder optimizer
groups receive the same coefficient. All objectives and trainable parameters
were included, but CPU FP32 differs from the unavailable RTX bf16 path and
local DIS-TR cannot be verified as identical to the original DIS-TR2. Total
router norms include boundary as well as utility gradients. The optional live
observer is required to quantify the actual RTX effect without extra graphs.

Recommended a single reviewed ablation of separate L2 clipping at 1 for the
router head and at 1 for all non-router parameters together, keeping the score,
losses, tile budgets, and existing optimizer groups fixed. This removes measured
clipping coupling but changes relative optimization and permits a larger total
norm, so it is not an established performance fix. No remedy, optimizer update,
or new training run was implemented. Model weights/buffers and all checkpoint
and production-source hashes were unchanged. Six targeted tests passed.
The report, CSVs, provenance, reproduction commands and plots are saved under
`analysis/router_score_clipping`.

## Separate router-head gradient clipping

Added `GRAD_CLIP_MODE = "separate_router"` to the DIS5K training configuration,
retaining `"global"` for exact reproduction of the original single clipping call.
The shared `gradient_clipping.py` helper identifies the router through ownership
by `model.decoder.router`, partitions currently trainable parameters into disjoint
router and non-router groups, and verifies complete, unique coverage. Membership
is rebuilt at each optimizer boundary to honor staged encoder unfreezing. Frozen
parameters are excluded in separate mode, missing gradients are left to PyTorch's
clipping implementation, and empty groups are safe. Each group uses L2 clipping
at the existing `GRAD_CLIP_NORM = 1.0` threshold. This removes the measured global
norm coupling in which a large router gradient suppressed segmentation gradients,
but deliberately permits a combined norm up to approximately sqrt(2). It changes
relative update magnitudes and has not been shown to improve segmentation accuracy.

Both `train.py` and `train_ddp.py` clip immediately before their existing optimizer
steps. Single-GPU training resolves the optional compile wrapper; DDP uses
`ddp_model.module` after synchronized backward. The existing difference in partial
accumulation handling remains: single-GPU steps only on complete accumulation
groups, while DDP also steps on the final batch. Accumulation scaling, backward
sequence, BF16 autocast settings, optimizer configuration, model, losses, routing
gradient mode, scores, and tile budgets were preserved. The helper keeps parameter
references only, without gradient copies, extra backward passes, or retained graphs.

Extended the existing opt-in `analysis/global_clip_audit.py` observer to recognize
the shared helper and log one preclip snapshot per optimizer boundary. It records
the clipping mode and applied router/non-router coefficients alongside its existing
norms and router squared-norm fraction. In separate mode the first clipping return
is explicitly identified as the router norm. Observation remains disabled unless
the diagnostic context is explicitly enabled.

Added eight focused regressions in `tests/test_gradient_clipping.py`, reusing the
existing norm observer and tiny real-model fixture. These cover ownership and
coverage, global equivalence, independent caps, router magnitude isolation, frozen
and missing gradients, actual production batch-loop accumulation boundaries,
compiled single-GPU ownership, two-process synchronized Gloo DDP clipping, unchanged
forward predictions and losses, and observer integration. The broader selection
of clipping, router isolation, utility routing, logging, scheduler, refinement,
and final-loss tests passed all 42 tests. Two strengthened frozen/missing-gradient
checks also passed separately. Compilation checks and `git diff --check` passed.
Validation used CPU fixtures and two CPU DDP ranks, without starting training or
measuring RTX 3060 VRAM usage or CUDA/NCCL execution.

Epoch 58 (TE1):
```
mIoU:     0.68628788
mIoU@0.5: 0.69109677
S-measure: 0.82923397
F-measure (adaptive/mean/max): 0.76935902 / 0.77909931 / 0.78637494
Weighted F-measure: 0.73973925
E-measure (adaptive/mean/max): 0.86851355 / 0.86801504 / 0.87153696
MAE:      0.05769697
HCE:      149.9
```

Epoch 58 (TE1-4):
```
mIoU:     0.74818266
mIoU@0.5: 0.75403577
S-measure: 0.85878402
F-measure (adaptive/mean/max): 0.83385202 / 0.83680461 / 0.84485556
Weighted F-measure: 0.80505375
E-measure (adaptive/mean/max): 0.91311365 / 0.91014120 / 0.91435845
MAE:      0.04970107
HCE:      1046.0
```

Stats:
```
epoch=058 train_final_bce=0.0243 train_final_iou=0.0624 train_final_ssim=0.2230 train_localized_bce=0.1296 train_localized_ssim=0.2322 train_refinement_loss=0.2457 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2431 train_final_global_loss=0.1113 train_final_loss=0.2341 train_refinement_region_fraction=0.1696 train_ssim_region_fraction=0.2567 train_gate64_mean=0.7096 train_gate128_mean=0.5236 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.3904 utility=2.8372 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0195 utility_contribution=0.5674 sampled_rho=0.2137 exploration=128.0 sampled_positive_capture=0.8460
epoch=058 eval_loss=2.7610 eval_iou=0.7689 eval_dice=0.8693 eval_gate64_mean=0.6629 eval_gate128_mean=0.6455 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5291, 0.0792, 0.0055)  128=(0.8628, 0.4866, 0.0513)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.6815, 0.1319, 0.0121)  128=(0.5830, 0.3452, 0.0523)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6196  IoU64: 0.6956  IoU128: 0.7383  IoU256: 0.7645  IoUfinal: 0.7689
Recovery 32->64: 0.3969  64->128: 0.3467  128->256: 0.2453  256->final: 0.0618
```

Epoch 71 (TE1):
```
mIoU:     0.68594396
mIoU@0.5: 0.69081514
S-measure: 0.82805762
F-measure (adaptive/mean/max): 0.77097618 / 0.78066618 / 0.78795004
Weighted F-measure: 0.74021628
E-measure (adaptive/mean/max): 0.86982241 / 0.86936443 / 0.87292699
MAE:      0.05737433
HCE:      147.9
```

Epoch 71 (TE2):
```
mIoU:     0.75445138
mIoU@0.5: 0.75923887
S-measure: 0.86189121
F-measure (adaptive/mean/max): 0.84082008 / 0.84274607 / 0.84988012
Weighted F-measure: 0.80827064
E-measure (adaptive/mean/max): 0.91201443 / 0.90901557 / 0.91273479
MAE:      0.05009042
HCE:      337.2
```

Epoch 71 (TE3):
```
mIoU:     0.79656052
mIoU@0.5: 0.80250953
S-measure: 0.88600822
F-measure (adaptive/mean/max): 0.87890680 / 0.87965053 / 0.88781293
Weighted F-measure: 0.85177997
E-measure (adaptive/mean/max): 0.94272004 / 0.93879928 / 0.94326147
MAE:      0.03944475
HCE:      706.0
```

Epoch 71 (TE4):
```
mIoU:     0.76352957
mIoU@0.5: 0.77231575
S-measure: 0.86737758
F-measure (adaptive/mean/max): 0.86218998 / 0.86209305 / 0.87227991
Weighted F-measure: 0.83428531
E-measure (adaptive/mean/max): 0.93369862 / 0.92770544 / 0.93405388
MAE:      0.04882871
HCE:      2904.4
```

Epoch 71 (TE1-4):
```
mIoU:     0.75012135
mIoU@0.5: 0.75621981
S-measure: 0.86083366
F-measure (adaptive/mean/max): 0.83822325 / 0.84128896 / 0.84945876
Weighted F-measure: 0.80863805
E-measure (adaptive/mean/max): 0.91456387 / 0.91122118 / 0.91561863
MAE:      0.04893455
HCE:      1023.9
```

Epoch 71 (VD):
```
mIoU:     0.75453583
mIoU@0.5: 0.76063742
S-measure: 0.86138903
F-measure (adaptive/mean/max): 0.83615748 / 0.83909572 / 0.84733190
Weighted F-measure: 0.80941348
E-measure (adaptive/mean/max): 0.91802137 / 0.91479798 / 0.91911935
MAE:      0.04872611
HCE:      1076.6
```

Stats:
```
epoch=071 train_final_bce=0.0210 train_final_iou=0.0569 train_final_ssim=0.2203 train_localized_bce=0.1147 train_localized_ssim=0.2257 train_refinement_loss=0.2275 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2282 train_final_global_loss=0.1045 train_final_loss=0.2183 train_refinement_region_fraction=0.1669 train_ssim_region_fraction=0.2519 train_gate64_mean=0.7107 train_gate128_mean=0.5775 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.4570 utility=2.4111 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0229 utility_contribution=0.4822 sampled_rho=0.2475 exploration=128.0 sampled_positive_capture=0.8643
epoch=071 eval_loss=2.7053 eval_iou=0.7703 eval_dice=0.8703 eval_gate64_mean=0.6851 eval_gate128_mean=0.5420 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5357, 0.0707, 0.0026)  128=(0.9294, 0.2307, 0.0088)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5993, 0.1075, 0.0075)  128=(0.9814, 0.3155, 0.0200)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6229  IoU64: 0.6967  IoU128: 0.7397  IoU256: 0.7662  IoUfinal: 0.7703
Recovery 32->64: 0.3818  64->128: 0.3366  128->256: 0.2460  256->final: 0.0620
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74688996 | 0.75170890 | 0.85593542 | 0.82922764 | 0.83159341 | 0.84038489 | 0.80245611 | 0.91582581 | 0.91304702 | 0.91716338 | 0.04997171 | 1352.6 |         598.97 |
|   48 |         4.69% | 0.75012474 | 0.75542968 | 0.85794923 | 0.83219500 | 0.83504818 | 0.84370465 | 0.80565700 | 0.91689737 | 0.91375915 | 0.91790295 | 0.04950387 | 1263.4 |         599.64 |
|   64 |         6.25% | 0.75089101 | 0.75634118 | 0.85850547 | 0.83285770 | 0.83576838 | 0.84436167 | 0.80632633 | 0.91710117 | 0.91391784 | 0.91808561 | 0.04938399 | 1234.0 |         599.55 |
|   80 |         7.81% | 0.75159652 | 0.75716372 | 0.85904237 | 0.83343586 | 0.83642264 | 0.84494188 | 0.80694442 | 0.91726535 | 0.91408270 | 0.91826822 | 0.04925888 | 1207.7 |         599.36 |
|   96 |         9.38% | 0.75218193 | 0.75785386 | 0.85955114 | 0.83398044 | 0.83697354 | 0.84543093 | 0.80745973 | 0.91738867 | 0.91422499 | 0.91842869 | 0.04916687 | 1184.0 |         598.41 |
|  112 |        10.94% | 0.75269373 | 0.75846337 | 0.85995107 | 0.83443514 | 0.83744172 | 0.84585883 | 0.80789371 | 0.91752064 | 0.91434995 | 0.91857185 | 0.04907704 | 1161.5 |         599.99 |
|  128 |        12.50% | 0.75315424 | 0.75900585 | 0.86032345 | 0.83484498 | 0.83785355 | 0.84622729 | 0.80827739 | 0.91764951 | 0.91447191 | 0.91871737 | 0.04899631 | 1143.2 |         599.17 |
|  160 |        15.62% | 0.75393625 | 0.75992539 | 0.86094772 | 0.83556525 | 0.83854707 | 0.84685330 | 0.80892037 | 0.91784105 | 0.91463454 | 0.91892179 | 0.04885022 | 1107.3 |         598.93 |
|  192 |        18.75% | 0.75453581 | 0.76063741 | 0.86138902 | 0.83615749 | 0.83909574 | 0.84733191 | 0.80941348 | 0.91802138 | 0.91479799 | 0.91911938 | 0.04872610 | 1076.6 |         597.94 |
|  384 |        37.50% | 0.75624518 | 0.76269629 | 0.86270749 | 0.83788786 | 0.84066378 | 0.84876427 | 0.81078796 | 0.91855867 | 0.91521573 | 0.91965140 | 0.04831318 |  976.3 |         599.38 |
| 1024 |       100.00% | 0.75668997 | 0.76322849 | 0.86307523 | 0.83834228 | 0.84108282 | 0.84913525 | 0.81114479 | 0.91872014 | 0.91534923 | 0.91981576 | 0.04817537 |  950.1 |         597.31 |

### Progressive decoder correction diagnostic

Added `analysis/progressive_decoder/diagnose.py` to measure correction and breakage on successive
native decoder grids without changing training or production inference. The diagnostic uses the
actual semantic gates and captured residual heads, checks decoder reconstruction and hook parity,
and hashes model parameters and buffers before and after inference. It streams one 1024 input at
a time, reports per-image categories, confidence and spatial summaries, connected broken regions,
and objective worst-case panels. Final K=192 refinement is opt-in. Full validation conclusions,
verified difficult-example identifiers, and a matched external stage-evaluation comparison remain
outstanding; the internal IoU check validates the evaluator primitive on identical grids only.

### Full DIS-VD progressive decoder results

Interpreted the completed 470-image runs in
`analysis/progressive_decoder/results/INTERPRETATION.md`. P128 does not have the
highest relative breakage rate. P256 repairs and breaks nearly equal pixel counts,
with a larger confident-reversal share than earlier transitions. Epoch 71 has a
modestly better P256 breakage profile than epoch 90. Epoch 90 improves pixel accuracy
while reducing pooled foreground IoU, demonstrating why the metrics must stay separate.
Residual correction control is a provisional next experiment, with suppression of
useful corrections as its main downside. Documented remaining attribution, example
identification, and independent evaluator-validation gaps rather than treating the
completed run as full protocol compliance.

### Confidence-location and P256 residual attribution extension

Extended the progressive diagnostic with mutually exclusive confidence/location bins,
correct conditional denominators, null empty-bin rates, direct A/B/C/D endpoint comparisons,
positive-gate sign checks, residual magnitude/ratio summaries (epsilon 1e-6), and geometric
foreground-hole proxies. Added objective deep-interior and residual-component panels with
fixed [-10, 10] logit scales. Three synthetic tests cover conditional denominators,
reconstruction failures, gate sign invariance, and nonadditive endpoint accounting.
Full matched GPU validation writes to `analysis/progressive_decoder/attribution_results`,
preserving the earlier analysis. No production or training source was changed.

The full attribution run completed for both checkpoints, all 470 images each. All 2,820
transition category records exactly reproduce the previous run. Strong P256 breakages lie
in the boundary band in 82.82% (epoch 71) and 81.36% (epoch 90) of cases. Gate-only sign
changes are zero. Residual corrections/breakages are 364,898/358,678 and 392,013/379,040,
respectively. Verified all five difficult example IDs against earlier indexed records and
reports, then generated dedicated matched panels. Five synthetic accounting tests pass.
Detailed findings, explicit denominator tables, per-image distributions, and limitations
are saved in `analysis/progressive_decoder/attribution_results`. Geometric enclosure is
reported as a proxy rather than claiming semantic hole-versus-missing-part predominance.

### Frozen-checkpoint P256 residual-strength ablation

Added `analysis/p256_residual_strength` to test the preregistered multipliers
0, 0.25, 0.5, 0.75, 1, 1.25, and 1.5 with fixed actual gated inherited logits
and additive residuals. The decoder runs once per image, with one first-image hook-parity
repeat per checkpoint; all sweep reconstruction and metrics run on CPU. Every lambda=1
image must match the previous diagnostic's IoU and four category counts before the sweep
can be interpreted. Added probability MAE, foreground precision/recall, spatial and confident
reversal counts, paired image bootstrap intervals, per-image optimal-scale upper bounds,
and exploratory associations including the existing input-grid 9x9 thin-foreground proxy.
Five focused tests pass. Downstream routing and refinement are deliberately omitted so
this experiment isolates the P256 residual without altering production behavior.

The full sweep completed all 470 DIS-VD images for both checkpoints, producing 6,580
image/scale rows. All lambda=1 logits, masks, IoUs, and four-category counts match the
frozen baseline; checkpoint files and model state remain unchanged. Six focused tests
pass. Both checkpoints peak at lambda=0.5 among the preregistered values. Mean per-image
IoU improves by 0.47599 percentage points at epoch 71 (95% image-bootstrap CI 0.33897 to
0.60740) and 0.63019 points at epoch 90 (0.47638 to 0.77912). Pooled IoU and probability
MAE also improve. IoU improves on 370/470 and 369/470 images, respectively, so the change
still harms a substantial minority. Increasing strength above one reduces mean IoU and
increases missed foreground overall; disabling the residual also underperforms partial
weakening. The evidence favors independently confirming a fixed strength adjustment before
architectural changes. Per-image oracle gains are upper bounds, not deployable performance.
Boundary density and the existing thin-prevalence proxy show exploratory associations with
weaker preference, while occupancy and mean inherited confidence have weak associations.
Verified and objectively selected panels illustrate both avoided interior holes and useful
fine-structure recovery lost through complete residual suppression. Downstream effects are
unmeasured because no routing or refinement passes were run.

### End-to-end P256 residual scaling validation

Added a separate diagnostic under `analysis/p256_end_to_end`. A scoped inference-only hook
scales the actual P256 residual head before the production decoder addition. The existing
router, confidence penalty, native refiner inputs, fusion, and source-resolution evaluator
therefore consume the modified logits consistently. Production files and defaults remain
unchanged. The experiment checks scale-one full-forward parity, uses the established
192-tile chunking strategy for all-tile refinement, commits per-condition/image records
atomically, and gates scaling on full historical DIS-VD baseline agreement. Four regression
tests exercise the real decoder, route selection, native refinement, preprocessing, and
source resizing. Required TE1-4 confirmation is the separate71 checkpoint at K=192; other
TE conditions are explicitly unrun. Historical comparisons use a 2e-5 absolute IoU tolerance
to accommodate reported rounding and deterministic-versus-historical backend differences.

The separate71 end-to-end baseline completed all 470 validation images and reproduced
historical source-resolution IoU at K=0/192/1024 as 0.7468900015/0.7545358162/0.7566899649,
within 2e-7 of the rounded references. Weighted F, MAE, and HCE also reproduce the logged
native-output values. Exact P256/final-logit and ordered-tile parity passed for scale one
at all three budgets. K=1024 truly refines all tiles and fits at approximately 1.35 GiB
of PyTorch-allocated memory on the GTX 1650 Ti. Seven regression tests pass, including
hook restoration on exceptions, forced-mask selection, duplicate/missing record accounting,
and correct F/E mean-curve aggregation. Scaled results and independent TE confirmation
remain pending; no transfer or generalization conclusion follows from baseline parity.

The global90 full-validation baseline also passed at K=0/192/1024 with IoU
0.7417983932/0.7524935162/0.7567177628. All six baseline conditions match their rounded
historical references within 6e-7. The scaled separate71 experiment then started through
the real decoder, dynamic routing, and refiner. Its fixed-routing counterfactual also
executes successfully through the existing forced-mask API, preserving the baseline tile
set while changing P256/refiner inputs. These are execution checks, not aggregate evidence
that final segmentation improves; paired scaled results and TE confirmation are pending.

The complete separate71 scaled DIS-VD experiment falsifies the primary transfer hypothesis.
At K=192, lambda=0.5 lowers mean native/source-resolution IoU from 0.7545358162 to
0.7488548984, a paired change of -0.0056809178 (95% image-bootstrap CI -0.0071622651 to
-0.0043411155). There are 150 improved and 320 worsened images. Weighted F falls by
0.0042080792, MAE rises by 0.0007129452, and HCE rises by 71.4447. Lambda=0.75 is less
harmful but still worse than one at K=192, with mean IoU change -0.0009218116.
The prior P256-grid IoUs reproduce exactly per image for all three scales. Nevertheless,
lambda=0.5 already loses 0.0080989539 IoU at K=0, before sparse refinement; the combined
native upsampling/threshold/source-evaluation step reverses the quarter-grid ranking.
This localizes the transfer failure before refinement without proving which evaluation
transform or geometric mechanism causes it. At K=1024, the loss remains -0.0049947262.
Dynamic routing helps compared with forcing the original tile set at lambda=0.5, adding
0.0012796662 IoU (95% CI 0.0008638091 to 0.0018338496), but does not rescue the overall
loss. Mean K=192 tile overlap is 167.0915/192, with mean Jaccard 0.775995. TE1-4
confirmation and the global90 scaled replication continue; these DIS-VD results do not
support promoting residual weakening or a learned controller to production.

TE1 completed all 500 images at K=192. Lambda=0.5 lowers mean source IoU from 0.6859438965
to 0.6833332745, a paired change of -0.0026106220 (95% CI -0.0038444107 to -0.0014599468),
with 172 improved and 328 worsened images. Weighted F changes by -0.0016729414, MAE by
+0.0001949793, and HCE by +16.726. The lambda=1 thresholded IoU is 0.6908151136,
reproducing the earlier TE1 mIoU@0.5 result. Lambda=0.75 has mean IoU change -0.0000993791,
with a confidence interval spanning zero. This first independent split does not support
residual weakening; aggregate TE1-4 confirmation remains pending and scales stay fixed.

TE2 completed all 500 images at K=192. Lambda=0.5 lowers mean source IoU from 0.7544513382
to 0.7514409624, a paired change of -0.0030103758 (95% CI -0.0038745583 to -0.0021836437),
with 174 improved and 326 worsened images. Weighted F changes by -0.0023244040, MAE by
+0.0003803237, and HCE by +39.532. Lambda=0.75 has a smaller negative IoU change of
-0.0003405507, with CI -0.0006667659 to -0.0000179767. Both completed independent splits
therefore disfavor halving the residual at final native resolution. TE3-4 and the global90
scaled replication remain pending; no scales or budgets are changed after these results.

TE3 completed all 500 images at K=192. Lambda=0.5 lowers mean source IoU from 0.7965604421
to 0.7916969445, a paired change of -0.0048634976 (95% CI -0.0062596141 to -0.0036888726),
with 125 improved and 375 worsened images. Weighted F changes by -0.0035821390, MAE by
+0.0005697677, and HCE by +62.5. Lambda=0.75 also has a negative IoU change, -0.0007469064
(CI -0.0012482465 to -0.0002810516). Three completed independent splits disfavor halving
P256 residuals at final native resolution. TE4 and the global90 scaled replication continue.

The primary independent TE1-4 confirmation completed all 2,000 images and all three scales
at K=192. Lambda=0.5 lowers aggregate mean source IoU from 0.7501213032 to 0.7445675319,
a paired change of -0.0055537713 (95% CI -0.0064051166 to -0.0047989065), with 559 improved
and 1,441 worsened images. Weighted F changes by -0.0042340156, MAE by +0.0007069964,
and HCE by +58.7165. Every individual TE split has a negative mean IoU change. TE4 has
the largest loss, -0.0117305898 (CI -0.0143050801 to -0.0095476138), with 88 improved and
412 worsened images. Lambda=0.75 is less harmful but also loses aggregate IoU,
-0.0010733649 (CI -0.0014415123 to -0.0007584070), with worse aggregate weighted F,
MAE, and HCE. These independent results do not support a production residual-strength
adjustment or a learned controller based on the quarter-grid gain. The global90 scaled
DIS-VD replication is still running; production defaults and checkpoint weights remain intact.

The end-to-end study completed all 15,400 unique per-image conditions: both checkpoints,
all 470 DIS-VD images at all three scales and K=0/192/1024, both fixed-routing controls,
and separate71 K=192 on all 2,000 TE1-4 images at all three scales. All 35 aggregate groups
(including TE1-4 pooled groups) are complete, with no failed conditions. Every K=1024
condition selected all 1,024 tiles and fully covered the refinement grid. Observed peak
PyTorch allocation was 1.3143 GiB; per-condition memory fields are conservative shared-run
upper bounds. Eight checkpoint/split/phase state checks passed, production-source and
checkpoint hashes remained unchanged, and all six P256-stage scale/checkpoint conditions
reproduced the earlier frozen experiment exactly per image.

Global90 also rejects residual halving at final native resolution. Its lambda=0.5 paired
IoU changes are -0.0065229186 at K=0, -0.0039859659 at K=192 (95% CI -0.0052761314 to
-0.0027589397), and -0.0042019478 at K=1024. At K=192, 174 images improve and 296 worsen;
weighted F changes by -0.0040581077, MAE by +0.0007028651, and HCE by +30.5894. Lambda=0.75
has a smaller K=192 change of -0.0001531789, with CI spanning zero. Global90 dynamic routing
helps lambda=0.5 versus forcing the baseline tile set by +0.0026652663 IoU (95% CI
+0.0015163306 to +0.0042926012); mean selected-set Jaccard is 0.718837. Thus tile reallocation
partly repairs the weakened input rather than explaining the overall loss.

Keep lambda=1.0. The earlier P256-grid gain reverses before native refinement, remains
negative after full refinement, and fails independent TE1-4 confirmation. Reducing the
residual removes enclosed foreground-hole pixels but increases missed thin pixels overall;
these geometric counts do not prove semantic causes. The read-only hook remains diagnostic,
with no production-default or architecture change. TE global90 and TE K=0/K=1024 were not
run. Results, paired bootstrap intervals, all metrics, router summaries, 144 whole-image
and native-detail panels, and verified difficult-example comparisons are saved under
analysis/p256_end_to_end/results. Seven focused tests passed. Exact executed sources and
identity are archived; four post-run line wraps were verified to preserve the Python AST
and recorded separately so current-source resumption remains auditable.

---

Investigated why halving the epoch-71 P256 residual improved the P256-grid diagnostic but 
reduced production K=0 source IoU. A fixed 20-image DIS-VD subset, including the five verified 
difficult examples and 15 samples from seed 25671, showed mean paired changes of +0.003214 on 
the original P256 grid and -0.023577 at source resolution; seven images reversed from 
improvement to regression. Continuous-logit interpolation before thresholding was the principal 
identified difference in these examples, while source-ground-truth sampling and source-mask 
interpolation also affected some cases. Re-binarizing the production source mask preserved all 
seven reversals. The reconstructed P256-only production predictions exactly matched the K=0 
outputs in all 40 cases, and 84.9% of newly broken pixels on the reversal images lay near 
ground-truth boundaries. The zero-quota routing result was stubbed to honor the no-selection 
constraint, so full unmodified forward parity was not claimed; saved production IoUs differed 
by at most 0.000003913. Results are explanatory, not a full-dataset benchmark. Code, per-image 
results, panels and limitations are in analysis/p256_resolution_discrepancy.

Traced progressive decoder semantic-error candidates on a fixed 25-image DIS-VD source-grid 
subset to distinguish early incorrect foreground hypotheses from resolution-limited details. 
With epoch 71, lambda 1 and K=0, P64 to P128 improved binary IoU on 20 images but introduced 11 
newly broken connected regions of at least 0.5% image area across seven images; eight retained 
at least half their original incorrect pixels at P256. P32 to P64 introduced 14 such regions 
across six images, while P128 to P256 introduced none. All 28 large P256 error components 
overlapped a P128 predecessor, although overlap does not establish that the entire component was 
inherited. Ring and music-stand panels show early inconsistent foreground hypotheses, while tree 
and parachute illustrate detail limitations and mixed later changes. These results are an 
explanatory subset, do not establish architecture causality, and do not justify changing 
production defaults. Source-resolution component lineages, deterministic manifest, accounting 
checks and ten panels are in analysis/source_error_lineage.

Investigated the epoch-71 P128 update on the existing 25-image source-resolution lineage subset. 
The additive P128 logit residual changed 99.0% of the combined pixels in the 11 large newly 
broken P128 regions, while each region belonged to a larger error component with pre-existing 
P64 error. The same residual corrected 3,348,576 source pixels and broke 2,518,936 relative to 
gated inherited logits, and also drove nearly all pixels in six substantial correction regions. 
Halving this residual improved mean P128 binary IoU by 0.00179 but decreased recomputed P256 
IoU by 0.00933; removing it or bypassing the existing P128 feature mixer lost more useful 
corrections and lowered mean P256 IoU by 0.17582 and 0.01803 respectively. Baseline source 
masks matched the previous diagnostic exactly, downstream P256 was recomputed for each 
intervention, and parameters and buffers remained unchanged. The 25-image frozen-checkpoint 
results do not justify a production change or establish retraining outcomes. Results, region 
attribution and panels are in analysis/p128_update_attribution.

Investigated whether inherited predictions and P128 encoder/decoder features distinguish 
large P128 error expansions from useful corrections on the existing 25-image epoch-71 subset. 
All 11 original breakages were reconstructed exactly and directly adjoined a same-type P64 error, 
but that geometry reflects the selected error regions and does not establish a general mechanism. 
Native-grid cross-ground-truth-class feature similarity had no matched harmful-versus-correction 
image pairs because many large regions were deep inside a class. Relative mixer-update magnitude 
was higher for harmful FP regions in four paired image summaries, but lower for harmful FN regions 
in both pairs, and a separately matched rack FP comparison reversed the FP direction. Inherited-logit 
confidence and persistent-error distances also had counterexamples and substantial matching 
limitations. These observational results do not reliably distinguish harmful from beneficial updates 
or justify a new training ablation; stop this P128-specific line rather than introduce another 
mechanism. Region descriptors, matching, validation and eight panels are in 
`analysis/p128_error_expansion`.

Audited the epoch-71 training objective on the fixed 25-image DIS-VD diagnostic manifest, using the actual training-mode primary-128/auxiliary-128 loss with seeded augmentation and no optimizer updates. The full objective, BCE reductions, side losses and source K=0 evaluation matched their existing implementations. Thin source-defined omissions occupied a median 0.130% of the final loss grid and contributed a median 3.0% of final BCE, versus 0.358% area and 6.3% BCE for ordinary boundary errors. Across the eight-image output-logit probe, median paired thin/boundary gradient ratios were 0.861 for BCE, 1.569 for IoU, 1.810 for SSIM and 0.983 for localized loss. P256 side-error weights elevated both thin omissions and edge-aligned false positives relative to remaining pixels. Whole-output BCE/IoU and BCE/SSIM gradient cosines were positive but often weak; shared-parameter interference was not measured. These source categories only partly remain errors after augmentation and refinement, so the observations do not establish a specific loss defect or justify tuning a coefficient. Prefer a prespecified controlled training comparison if an independent objective hypothesis exists, rather than further frozen-checkpoint probing. Detailed loss inventory, region attribution, gradient sensitivity and panels are in analysis/training_objective_audit.

### Soft P128/P256 side targets

Changed only the target binarization for P128/P256 side losses, retained all loss coefficients and 
architecture settings, and compare against a matched baseline. This has a clear mechanistic 
rationale for fine structures, but could worsen calibration or background-edge false positives.

Verified weighted side soft-IoU with fractional targets against an independent scalar
calculation and checked its logit gradients numerically. Area pooling preserves
fractional values and the weighted product intersection/union matches the intended
formula. This soft-IoU definition does not give zero loss for matching fractional
predictions and targets; details are in `analysis/weighted_side_iou_fractional/REPORT.md`.

Epoch 24 (TE1):
```
mIoU:     0.68112751
mIoU@0.5: 0.68549276
S-measure: 0.82571755
F-measure (adaptive/mean/max): 0.76269995 / 0.77284854 / 0.78252922
Weighted F-measure: 0.73488037
E-measure (adaptive/mean/max): 0.86494116 / 0.86658846 / 0.87135528
MAE:      0.05869094
HCE:      169.9
```

Stats:
```
epoch=024 train_final_bce=0.0403 train_final_iou=0.0944 train_final_ssim=0.2364 train_localized_bce=0.2072 train_localized_ssim=0.2806 train_refinement_loss=0.3475 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.3158 train_final_global_loss=0.1466 train_final_loss=0.3203 train_refinement_region_fraction=0.1729 train_ssim_region_fraction=0.2639 train_gate64_mean=0.7312 train_gate128_mean=0.5797 train_gate256_mean=0.9523 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.4384 utility=1.7520 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0219 utility_contribution=0.3504 sampled_rho=0.1591 exploration=128.0 sampled_positive_capture=0.8454
epoch=024 eval_loss=2.1882 eval_iou=0.7575 eval_dice=0.8620 eval_gate64_mean=0.7250 eval_gate128_mean=0.5463 eval_gate256_mean=0.9602 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4256, 0.0870, 0.0163)  128=(0.9821, 0.2285, 0.0056)  256=(0.0024, 0.0001, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4403, 0.1017, 0.0147)  128=(0.9859, 0.3305, 0.0088)  256=(0.0006, 0.0000, 0.0000)
IoU32: 0.5937  IoU64: 0.6795  IoU128: 0.7284  IoU256: 0.7538  IoUfinal: 0.7575
Recovery 32->64: 0.4346  64->128: 0.3425  128->256: 0.2087  256->final: 0.0506
```

Epoch 48 (TE1):
```
mIoU:     0.68478883
mIoU@0.5: 0.68952625
S-measure: 0.82920543
F-measure (adaptive/mean/max): 0.76856312 / 0.77780782 / 0.78463790
Weighted F-measure: 0.73837893
E-measure (adaptive/mean/max): 0.86937317 / 0.86930899 / 0.87293121
MAE:      0.05781595
HCE:      163.8
```

Stats:
```
epoch=048 train_final_bce=0.0275 train_final_iou=0.0709 train_final_ssim=0.2266 train_localized_bce=0.1499 train_localized_ssim=0.2539 train_refinement_loss=0.2768 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2622 train_final_global_loss=0.1196 train_final_loss=0.2580 train_refinement_region_fraction=0.1660 train_ssim_region_fraction=0.2516 train_gate64_mean=0.7729 train_gate128_mean=0.6068 train_gate256_mean=0.9985 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.5181 utility=1.9122 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0259 utility_contribution=0.3824 sampled_rho=0.2504 exploration=128.0 sampled_positive_capture=0.8768
epoch=048 eval_loss=2.3256 eval_iou=0.7597 eval_dice=0.8634 eval_gate64_mean=0.7314 eval_gate128_mean=0.5639 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3330, 0.0496, 0.0050)  128=(0.8680, 0.2525, 0.0142)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4367, 0.0854, 0.0110)  128=(0.9270, 0.3495, 0.0248)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6132  IoU64: 0.6905  IoU128: 0.7355  IoU256: 0.7546  IoUfinal: 0.7597
Recovery 32->64: 0.4000  64->128: 0.3092  128->256: 0.1794  256->final: 0.0603
```

Epoch 57 (TE1):
```
mIoU:     0.67879509
mIoU@0.5: 0.68349006
S-measure: 0.82434212
F-measure (adaptive/mean/max): 0.75888068 / 0.76823238 / 0.77569356
Weighted F-measure: 0.72946140
E-measure (adaptive/mean/max): 0.86307025 / 0.86335781 / 0.86721748
MAE:      0.06137384
HCE:      153.2
```

Stats:
```
epoch=057 train_final_bce=0.0241 train_final_iou=0.0653 train_final_ssim=0.2239 train_localized_bce=0.1306 train_localized_ssim=0.2451 train_refinement_loss=0.2531 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2439 train_final_global_loss=0.1128 train_final_loss=0.2393 train_refinement_region_fraction=0.1678 train_ssim_region_fraction=0.2561 train_gate64_mean=0.7768 train_gate128_mean=0.6301 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.5168 utility=1.8903 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0258 utility_contribution=0.3781 sampled_rho=0.2191 exploration=128.0 sampled_positive_capture=0.8554
epoch=057 eval_loss=2.4652 eval_iou=0.7616 eval_dice=0.8647 eval_gate64_mean=0.7522 eval_gate128_mean=0.5984 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3315, 0.0435, 0.0037)  128=(0.6685, 0.2588, 0.0123)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.3837, 0.0739, 0.0103)  128=(0.7331, 0.3156, 0.0141)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6172  IoU64: 0.6904  IoU128: 0.7370  IoU256: 0.7574  IoUfinal: 0.7616
Recovery 32->64: 0.3840  64->128: 0.3042  128->256: 0.1841  256->final: 0.0545
```

Epoch 58 (TE1):
```
mIoU:     0.68513464
mIoU@0.5: 0.68991898
S-measure: 0.82842804
F-measure (adaptive/mean/max): 0.76859057 / 0.77871767 / 0.78663603
Weighted F-measure: 0.73947027
E-measure (adaptive/mean/max): 0.86835831 / 0.86717114 / 0.87061227
MAE:      0.05947653
HCE:      153.3
```

Epoch 58 (TE1-4):
```
mIoU:     0.74720089
mIoU@0.5: 0.75304642
S-measure: 0.85798004
F-measure (adaptive/mean/max): 0.83137923 / 0.83505212 / 0.84427427
Weighted F-measure: 0.80401508
E-measure (adaptive/mean/max): 0.91097330 / 0.90806825 / 0.91221827
MAE:      0.05096601
HCE:      1035.3
```

Stats:
```
epoch=058 train_final_bce=0.0242 train_final_iou=0.0649 train_final_ssim=0.2236 train_localized_bce=0.1313 train_localized_ssim=0.2438 train_refinement_loss=0.2532 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2437 train_final_global_loss=0.1126 train_final_loss=0.2392 train_refinement_region_fraction=0.1670 train_ssim_region_fraction=0.2548 train_gate64_mean=0.7789 train_gate128_mean=0.6120 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.5398 utility=1.8515 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0270 utility_contribution=0.3703 sampled_rho=0.2288 exploration=128.0 sampled_positive_capture=0.8617
epoch=058 eval_loss=2.4472 eval_iou=0.7633 eval_dice=0.8658 eval_gate64_mean=0.7550 eval_gate128_mean=0.5667 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.3204, 0.0394, 0.0036)  128=(0.7721, 0.2659, 0.0140)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.3705, 0.0786, 0.0115)  128=(0.9361, 0.3258, 0.0153)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6160  IoU64: 0.6919  IoU128: 0.7385  IoU256: 0.7586  IoUfinal: 0.7633
Recovery 32->64: 0.3894  64->128: 0.3057  128->256: 0.1825  256->final: 0.0613
```

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.73905190 | 0.74344684 | 0.84941510 | 0.82155383 | 0.82460378 | 0.83485706 | 0.79514099 | 0.91076127 | 0.90753301 | 0.91169865 | 0.05259305 | 1379.7 |         608.57 |
|   48 |         4.69% | 0.74271943 | 0.74768315 | 0.85166453 | 0.82378501 | 0.82733350 | 0.83742508 | 0.79798067 | 0.91127658 | 0.90802290 | 0.91220406 | 0.05218920 | 1279.6 |         636.32 |
|   64 |         6.25% | 0.74354724 | 0.74866273 | 0.85248707 | 0.82445833 | 0.82806732 | 0.83807729 | 0.79866506 | 0.91143058 | 0.90814930 | 0.91234105 | 0.05207065 | 1249.7 |         599.36 |
|   80 |         7.81% | 0.74418070 | 0.74941678 | 0.85297202 | 0.82501402 | 0.82864187 | 0.83858907 | 0.79918969 | 0.91157846 | 0.90825897 | 0.91245710 | 0.05196316 | 1222.6 |         598.78 |
|   96 |         9.38% | 0.74474555 | 0.75007985 | 0.85339883 | 0.82552001 | 0.82915743 | 0.83904997 | 0.79965891 | 0.91170291 | 0.90838713 | 0.91259660 | 0.05186202 | 1199.3 |         596.41 |
|  112 |        10.94% | 0.74523131 | 0.75065774 | 0.85376264 | 0.82598537 | 0.82961643 | 0.83943010 | 0.80005862 | 0.91182844 | 0.90849355 | 0.91270999 | 0.05178053 | 1177.8 |         597.02 |
|  128 |        12.50% | 0.74568680 | 0.75119454 | 0.85410640 | 0.82643173 | 0.83005516 | 0.83979189 | 0.80045737 | 0.91195429 | 0.90861256 | 0.91283813 | 0.05169266 | 1158.0 |         596.21 |
|  160 |        15.62% | 0.74639751 | 0.75204672 | 0.85466204 | 0.82721684 | 0.83077055 | 0.84030839 | 0.80105741 | 0.91215773 | 0.90873993 | 0.91297498 | 0.05153757 | 1122.8 |         596.67 |
|  192 |        18.75% | 0.74696330 | 0.75272166 | 0.85511525 | 0.82790146 | 0.83136436 | 0.84075166 | 0.80154885 | 0.91238376 | 0.90890927 | 0.91315592 | 0.05140752 | 1092.7 |         595.97 |
|  384 |        37.50% | 0.74861792 | 0.75472636 | 0.85650894 | 0.82995040 | 0.83320075 | 0.84209590 | 0.80298748 | 0.91309587 | 0.90950375 | 0.91378801 | 0.05096560 |  994.2 |         598.40 |
| 1024 |       100.00% | 0.74893124 | 0.75511347 | 0.85682321 | 0.83043047 | 0.83362893 | 0.84235113 | 0.80328258 | 0.91325535 | 0.90964875 | 0.91393434 | 0.05083558 |  972.5 |         596.77 |

## Finalizing Results

With time running short, the next step is to take the previous best results for epoch 71 in
[Separate router-head gradient clipping](#separate-router-head-gradient-clipping) and do an 
augmented run. Given more time, I would push this further, but I don't quite have the time 
for that.

That run's log: `logs/2026-11-05_00-11-46_029547Z/`

Then, do a skin region segmentation run. This will eat through most of my remaining time.

### Finalizing: DIS Augmented



### Finalizing: Skin Augmented




### Canonical DIS OpenCL performance test setup

Added `onnx_perf.benchmark_opencl` for fresh fixed-K (128, 192, 256), batch-one
FP32 exports from `checkpoints/baseline_dis/best.pt`, because the existing ONNX
artifacts are stale. Reuses the checkpoint loader, selects K through the model's
explicit primary tile budget, disables export optimization to preserve attention
epsilon, and stores exports and SHA256 provenance in `analysis/opencl_baseline_dis/`.
The separate benchmark stage requires an explicit OpenCL device ID, validates CPU
and OpenCL outputs against eager PyTorch, records provider placement and fallback,
and collects host-to-host latency with profiling outside the timed section.
Inspected the supplied wheel: it is a plugin requiring ONNX Runtime 1.23.2 and
PyOpenCL 2026.1.3. Installation and execution commands are documented in the ONNX
performance README. Performance tests have deliberately not been run while model
evaluation is in progress; GPU compatibility and speed remain unverified.

Exported all three canonical K variants successfully on CPU. Each graph passes
ONNX checker (IR 10, opset 21), with checkpoint and model hashes recorded in its
manifest. CLI help, Python syntax, and line lengths were checked without running
inference benchmarks. The wheel and its dependencies remain uninstalled.


### Native ONNX Runtime abort investigation setup

The first user-run OpenCL performance attempt aborted with an out-of-range
`std::vector<onnxruntime::EpNode*>` assertion after CastLike folding warnings.
The saved report only says started and cannot distinguish the failing backend.
Added an initialization-only stage and GDB reproduction command to capture the
native stack without inference or performance testing. Located a byte-identical
wheel in the local runtime implementation artifacts, making matching plugin
source available for follow-up. No stack has yet established the root cause.
Reports now persist execution phases and completed backend results, with separate
run directories so the aborted report can be retained. Added graph optimization
controls while preserving original graph/all-optimization defaults for reproduction.
Separately prepared checked graphs replacing 133 CastLike nodes per K with explicit
Cast nodes. This addresses graph compatibility warnings but is not evidence of a
fix for the abort. No runtime initialization or performance tests were run here.


### Located the OpenCL native abort in Clip compilation

Read the user-captured GDB log: initialization reproduced SIGABRT before inference.
Matched the installed stripped plugin to a local unstripped binary by GNU build ID,
then resolved three plugin return addresses using disassembly. The abort occurs
inside ORT after the plugin calls ValueInfo_GetValueProducer through
ValueInfoIsPresentNodeInput while compiling Clip optional bounds. This establishes
the triggering path, not the ultimate ownership of the metadata/API bug. Saved
addresses, matching source, and limitations in
`analysis/opencl_baseline_dis/abort_findings.md`.
Added optional Clip-free graphs (36 Clip nodes replaced with equivalent Max/Min
per K), a prepare-clip stage, and explicit graph selection for initialization and
benchmarks. All three variants pass ONNX checker. Original graphs and crash logs
are retained. No initialization, numerical inference validation, or performance
measurements have been run by the agent; workaround success remains unverified.


### OpenCL execution triggers AMD GPU context loss

The user reported an amdgpu guilty-context hard recovery followed by process
abort after successful Clip-free session initialization. The retained K=128 run
report identifies `opencl_validation` as the last phase, with only the prior CPU
backend completed. The failure occurred on the first OpenCL inference, before
OpenCL timing, so there is no valid OpenCL correctness or performance result.
The message alone does not identify the failing operator or distinguish kernel,
driver, timeout, and memory/resource causes. No GPU execution was retried.
Removed CPU ONNX session creation and timing from the OpenCL benchmark at the
user's request because separate ONNX tests cover CPU performance. Retained CPU
eager PyTorch solely for output validation, and CPU partitions where the OpenCL
session requires fallback. Updated the README to distinguish these behaviors.


### Isolated the iGPU execution failure to ScatterND

Added a single-forward GDB diagnostic in `analysis/opencl_execution_trace/` using
the matching symbol-bearing plugin binary via its library override, without
changing the installed wheel. The first setup attempt stopped before inference
because ORT cannot serialize compiled provider nodes; removed that unnecessary
save option before retrying. The traced K=128 forward then reproduced the AMD
GPU context loss: 106 compute callbacks returned, callback 107 entered ScatterND,
launched 63,488 work items, and never returned. The main-thread stack waits on
ScatterND output readback while a Rusticl worker aborts. No CPU ONNX performance
tests or benchmark sweep ran.
The plugin's ScatterND source scans every update element for every output
work item. The likely matching encoder attention-mask slice update has 63,488
outputs and 61,504 updates, implying about 3.9 billion loop iterations. An
excessively long kernel/timeout is a strong hypothesis, not a confirmed driver
root cause; exact node identity and failing tensors were not captured.
Saved the full trace, summary, findings, and generation code for small and
suspected-size single-node ScatterND reproducer graphs. Both pass ONNX checker;
neither standalone case was launched on the GPU, avoiding another deliberate
reset. The next fix should bound ScatterND work or exclude it from the provider
before another whole-model execution. The tracing script is specific to the
verified x86-64 plugin build and must be checked again for another binary.


### Imported and repaired the OpenCL provider implementation

Copied the matching implementation into `onnx_perf/onnxruntime_opencl/`, including
source, public headers, Python wrapper, build metadata, tests, and documentation.
Excluded the old checkout's VCS data, caches, virtual environment, build products,
and experiment outputs. Recorded provenance and local changes; copied the SDK
into an ignored local dependency folder so builds do not depend on the archived
implementation directory. Added a local build script and made the OpenCL runner
select this build explicitly and record its SHA256. The installed wheel is unchanged.

Replaced quadratic ScatterND and ScatterElements kernels with shared bounded-work
execution using host-built per-destination update lists. Preserved ordered duplicate
reductions and the prior last-write behavior for non-reducing duplicate indices,
without introducing floating-point atomics. This adds host planning/readback and
linear temporary memory, so it is not a claim of optimal GPU throughput.
Fixed the Clip initialization abort by checking optional input names instead of
querying value producers in compiled subgraphs. The original ONNX graph can be
used without the Clip rewrite.

A single original-model forward still reset the GPU after the scatter fixes.
A traced follow-up passed 1,614 callbacks, then reset in GroupNormalization.
Its implementation repeated a complete group reduction for every output pixel.
Replaced that with a cooperative reduction and normalization once per group.
The next forward passed that point but failed normally at TopK because the
runtime retained only indices. Added logical-to-runtime output mapping for pruned
and reordered TopK outputs while retaining the existing selection kernel.

The local Release library builds with the project's strict compiler warnings.
All 26 focused GPU correctness cases pass: scatter reductions, duplicates,
negative indices, rank-three and scalar updates, empty updates, previously
resetting ScatterND dimensions, model-sized ScatterElements, Clip bound variants,
small/full-resolution GroupNormalization against CPU PyTorch, and TopK with
pruned/reordered outputs. The model-sized normalization's maximum absolute error
against PyTorch was about 4.8e-6. No CPU ONNX benchmark or performance sweep ran.
Validation code/results and full-model attempt logs live in
`analysis/opencl_local_fix/`. A final original K=128 forward is being checked
separately for end-to-end completion and numerical agreement.


The final original K=128 OpenCL forward completed without a GPU reset and produced
finite logits. A separate eager PyTorch CPU reference on the same seeded input
confirmed numerical agreement (rtol/atol 1e-3): maximum absolute error 4.7684e-5,
mean absolute error 4.6897e-6. Saved checkpoint, ONNX graph, and fixed-plugin hashes
in `analysis/opencl_local_fix/provenance.json`, alongside the 26-case GPU validation
report and full-forward numerical report. Added a native patch file relative to
the imported source and documented local build/use and the host-planning costs.
No performance sweep or CPU ONNX benchmark was run. Full K=192/256 execution and
sustained repeated execution remain unverified.


### Canonical FP32 CPU, CUDA EP, and TensorRT EP sweep setup

Prepared a K=128/192/256 sweep for the canonical baseline_dis checkpoint using
the existing benchmark_session, profile_session, make_session, and Col2Im
lowering helpers. The current imported runtime is CPU-only ORT 1.23.2 despite
GPU ORT package metadata also being installed. Installed GPU ORT 1.29.0 into an
isolated ignored analysis dependency directory to avoid changing the working
OpenCL environment. Updated the shared TensorRT preloader to locate tensorrt_libs
through its Python package instead of assuming it is next to the active ORT
package, which is necessary for the isolated runtime.
The sweep uses batch-one FP32, four CPU threads, five warmups, and 30 timed
synchronous host-input/host-output forwards. It validates against seeded eager
PyTorch references and records actual provider placement, setup/build time,
raw latency samples, and graph/checkpoint hashes. TensorRT FP16 and INT8 are
disabled; CPU fallback and CUDA fallback under TensorRT are included in timing
and recorded in profiles. Fresh prepared graph variants reuse the hash-verified
canonical exports, fold constants with ORT basic optimization, and lower
nonoverlapping Col2Im for GPU provider support. Code/results live in
`analysis/onnx_cpu_cuda_trt_sweep/`. Measurements are pending at this point.


The CPU/CUDA/TensorRT sweep completed successfully for all nine configurations.
For K=128/192/256, median FP32 host-I/O latency was respectively
2912.806/3274.982/3718.470 ms on Ryzen 7 4800H CPU (four threads),
570.126/642.539/715.589 ms on GTX 1650 Ti CUDA EP, and
295.641/337.918/381.873 ms on TensorRT EP. All passed PyTorch numerical checks;
maximum absolute logit error across the sweep was 2.2316e-4.
CUDA profiles contain 1,128 GPU nodes and 30 CPU Reshape/Sub operations per K.
TensorRT profiles contain a single whole-model partition without recorded CPU
or CUDA fallback. Engine construction took approximately 298.8/102.0/131.3 seconds
and is excluded from inference timings; later budgets reused the first tactic
timing cache. TensorRT skipped candidates exceeding available GPU memory but
successfully built all engines. Saved raw samples, profiles, numerical checks,
model/checkpoint hashes, environment metadata, and summary JSON/CSV/Markdown in
`analysis/onnx_cpu_cuda_trt_sweep/`. The normal OpenCL/ORT installation was not
changed by the isolated GPU runtime used for these measurements.


### Eight-thread CPU and Swin-specific export optimization audit

At the user's request, started an eight-thread CPU K=128/192/256 sweep using
the same prepared graphs, seeded input, five warmups, 30 timed forwards, and
numerical checks as the four-thread sweep. Added thread, model-directory, and
output-directory controls to the reusable analysis runner so these reports do
not overwrite the baseline. Made ORT_ENABLE_ALL explicit in the shared session
helper; it was already the runtime default in the completed sweep.

The user pointed out the historical Swin/SwinV2 folding path. The recent sweep
had ORT basic constant preprocessing and full runtime optimization, but had not
explicitly applied runtime_optimization.specialize plus runtime_onnx.fold_static_data.
Located the existing frozen relative-position/QKV bias and shifted-window mask
specializations, SDPA alternative, and bounded geometry folding routine. Prepared
a controlled canonical K=192 FP32 cached-vs-SDPA export audit with the historical
exporter optimization enabled. GPU preparation/timing follows the CPU thread
runs to avoid contention. All new code/results live in
`analysis/cpu_threads_gpu_audit/`; checkpoint/training code is unchanged.

The saved near-five-images/s result found in the existing records is the older
EfficientViT-B2 QInt8 TensorRT model (204.1 ms median), with a different checkpoint
and precision. The Swin study separately recorded roughly 302 ms at K=192 FP32
and roughly 236 ms with TensorRT mixed FP16. Those records do not by themselves
establish the cause of the current model's timing difference; the controlled
Swin export audit is intended to measure the omitted specialization directly.


The eight-thread CPU sweep passed all numerical checks. Median latencies for
K=128/192/256 were 2599.111/2920.554/3312.741 ms, versus four-thread medians
2912.806/3274.982/3718.470 ms. This is about 10.8-10.9% lower latency; doubling
threads does not double throughput on this workload.

Explicitly reapplied the historical SwinV2 specialization and geometry folding
to the canonical checkpoint at K=192, with both cached cosine attention and SDPA.
Cached eager logits matched the original exactly on the seeded input; SDPA eager
maximum absolute logit error was 2.7657e-5. Both variants used optimized export,
fold_static_data, ORT basic preprocessing, Col2Im lowering, and full runtime
optimization. Controlled CUDA EP medians were 628.379/628.201 ms (cached/SDPA),
versus the original 642.539 ms. Both removed all CPU fallback, executing 1,026
CUDA nodes instead of 1,128 CUDA nodes plus 30 CPU shape operations.
TensorRT medians were 338.909/337.702 ms versus 337.918 ms originally, which is
no material improvement. All four GPU runs passed numerical validation and both
TensorRT variants executed the whole model as one partition. No FP16 or INT8
was introduced to produce these comparisons.

The initial sweep omitted the explicit Swin-specialized export path, although
its full ORT runtime optimization was enabled. Restoring that path changes CUDA
placement and gives a small measured gain, but does not recover five images/s
for this current FP32 model. The current canonical model has 29,854,819 parameters
versus 28,894,219 in the historical Swin report; parameter count alone cannot
establish the cause of the remaining timing difference. Recorded source/export
hashes, model configuration, raw samples, placement and comparison summaries in
`analysis/cpu_threads_gpu_audit/`. The K=192 GPU audit was deliberately controlled
rather than redoing every GPU budget after TensorRT showed no benefit.


### Command-driven mixed and full-FP16 ONNX evaluation setup

Added `onnx_perf.benchmark_precision` at the user's request, without preparing
models or executing inference/benchmarks. Its commands prepare canonical cached
SwinV2 exports with the historical geometry-folding path and evaluate K=128/192/256
in three separate modes: TensorRT mixed FP16 on an FP32 graph, full-FP16 graphs
on CUDA EP, and full-FP16 graphs on TensorRT EP. The full graph conversion uses
ORT's bundled converter with no operator accuracy blocklist and FP16 weights
and graph I/O. Schema-required control types and backend accumulation may still
be FP32; converter constant clipping is recorded rather than hidden.

The runner reuses existing benchmark/session-library/folding helpers, selects the
isolated GPU runtime, retains the original checkpoint, and prints per-case speed,
FP32 logit/probability differences, mask disagreement, placement, and a final
comparison table. Finite differences beyond the reference tolerance remain
visible while permitting speed measurement; --require-close makes them fatal.
Nonfinite outputs always suppress timing. It is a synthetic numerical smoke
check, not a full dataset accuracy evaluation. Models and references are hashed,
preparation resumes verified budgets, runs have independent report directories,
and versioned precision-specific TensorRT engine/tactic caches are reused.
Documented commands and tradeoffs in the ONNX README and created the new results
folder `analysis/onnx_precision_sweep/`. Only CLI help, syntax and line lengths
were checked; no exports, conversion runs, or GPU/CPU inference were run.


### ONNX RAM/VRAM logging and full-mode sweep setup

The user stopped the precision sweep and requested memory logging plus commands
for the full ONNX set. Added an independent-process sampler using psutil process
RSS and NVML compute-process VRAM, so ORT/TensorRT native calls holding the main
GIL do not block collection. It records timestamped raw samples, baselines,
phase-specific absolute peaks and increments, per-device process and whole-device
GPU memory, and the separate cumulative Linux RSS high-water mark. Process VRAM
includes ORT/TensorRT/context allocations outside PyTorch's allocator; whole-device
usage is explicitly separate and can include other applications. RSS excludes
external compiler child processes and the observer.

Added setup, first-forward/lazy-build, validation, warmup and warmed steady-state
memory phases. Sampling pauses during timed forwards and resumes for separate
untimed inference, avoiding NVML polling overhead in latency measurements. Default
sampling is 50 ms with five additional memory forwards, so sub-interval memory
spikes can still be missed. NVML initialization/query failures are explicit errors.
Cold-cache mode uses new per-case caches instead of deleting existing engines,
allowing engine-construction peaks to be distinguished from cached session setup.

Expanded the default sweep to CPU/CUDA/TensorRT FP32 baselines plus TensorRT mixed
FP16 and full-FP16 CUDA/TensorRT graphs, for all three K budgets (18 cases). CPU
runs default to eight threads and GPU runs to four. All modes print memory peaks
alongside speed and numerical checks. Added preparation-provenance migration so
the logging-only change can reuse verified exports from the stopped sweep without
unnecessary re-export. Installed the small memory dependencies and recorded exact
versions in `onnx_perf/requirements-memory.txt`.

Three CPU-only unit tests passed: RSS allocation/phase separation and paused
sampling, continued collection during a parent GIL hold, and safe legacy export
provenance reuse with rejection of changed weights. CLI/syntax checks passed.
No ONNX export, ONNX inference, GPU sampler execution, or benchmark sweep was run
by the agent. Commands and sampled-peak limitations are documented in the ONNX
README and `analysis/onnx_precision_sweep/README.md`.


### FP16 nonfinite-logit failure: preserve normalization accumulation before conversion

Resumed the user's stopped precision sweep failure at
`analysis/onnx_precision_sweep/runs/20261109T194548_794435Z/`.
CUDA FP16 reported exactly K*32*32 nonfinite pixels, pointing to the refinement
branch. Prefix probes traced the problem upstream to the high-resolution detail
GroupNormalization statistics. ORT basic preprocessing had inlined these functions
into explicit FP32 stash operations before blanket FP16 conversion. The converter
then changed those required statistics casts and reductions to FP16. The first
GroupNormalization variance already contained NaNs and the second had all-NaN
variance, contaminating refined tiles while the coarse prediction remained finite.

Added `onnx_perf.precision_conversion.convert_full_fp16`, converting the saved
geometry graph before ORT normalization inlining. GroupNormalization retains its
schema-defined FLOAT stash type while graph data, weights and I/O remain FP16;
no whole-operator accuracy blocklist is introduced. Added conversion-policy
versioning, rejection of the old unsafe input stage, and regression tests for
FP16 data with FP32 stash semantics. The new `--stage repair-fp16` reconverts
saved geometry graphs without full re-export, preserves failed graphs/manifests
for provenance, verifies existing FP32/reference hashes, and updates only FP16
artifacts. Repaired all three K budgets in the existing prepared directory.

A corrected K=128 CUDA forward was finite even with the original cuDNN plan
warning, separating that message from the NaN cause. For full-FP16 graphs, also
allow CUDA EP's default cuDNN plan selection (`use_tf32=1`) instead of vetoing
FP16 plan classes through the FP32 comparison setting. FP32/mixed graph settings
remain at use_tf32=0. On this GTX 1650 Ti there is no TF32 hardware. With the
adjusted option, single CUDA forwards at K=128/192/256 were finite, emitted no
cuDNN no-execution-plan errors, and had zero foreground-mask disagreement on the
saved synthetic input. Strict FP32 logit equivalence still fails, as is reported
for reduced precision; maximum logit error was about 0.096. This is not dataset
accuracy validation. A separate TensorRT K=128 single forward also completed
with finite output, zero mask disagreement and one TensorRT partition executing
the graph. Its maximum logit error was 0.2034 and maximum probability error was
0.00004023, with strict FP32 allclose failing. The cold engine build took about
17 minutes; TensorRT K=192/256 remain for the user's sweep.

Diagnostic code, prefix results, logs, and corrected-graph checks live in
`analysis/fp16_nonfinite_fix/`. Five CPU unit tests covering conversion and memory
monitoring passed. Focused GPU forwards were run with approval; no latency or
full precision/memory sweep has been rerun by the agent.

### PyTorch benchmark FP16 execution modes

Expanded `benchmark.py` to include eager and compiled CUDA AMP FP16 and static
FP16 alongside FP32 by default. Static FP16 casts model floating-point parameters,
buffers, and normalized inputs before execution, with autocast disabled. Each
combination uses the same warm-up duration, total/mean/median/p95 latency,
throughput, and warm-up/inference peak allocated/reserved CUDA memory reporting.
Compiled speedups are reported separately for each precision. Added `--precision`
selection and retained `--amp` as an AMP-only alias; CPU defaults remain FP32.
FP32 disables TF32 explicitly so the AMP setting cannot carry into other modes.
Python syntax and benchmark whitespace checks passed. The project log has existing
whitespace warnings outside this change. No benchmark or model inference was run,
as requested; FP16 runtime support and numerical behavior remain unverified.


### IS-Net leave-one-out prediction comparisons

Added `scripts/compare_isnet_leave_one_out.py` to compare the six DIS augmentation
checkpoints through an explicit allowlist that excludes both Skin models. The
selection retains the four requested architecture examples and adds a mosquito,
eyeglasses, harp, wheel, lobster, and bonsai after visual inspection across
DIS-TE1–4. These expose thin structures, internal holes, low contrast, and clutter
without selecting examples based on model scores. Exact checkpoint folder names
label the figures so augmentation naming is not silently reinterpreted.

Outputs go into `figures/isnet_leave_one_out/predictions/`: ten comparison panels,
a combined overview, 60 native-resolution continuous masks, per-image IoU@0.5 and
MAE, and a manifest with exact input paths and selection reasons. Inference reuses
`evaluate_isnet.py` at 1024×1024 in FP32, with compilation and AMP disabled and the
existing per-image min-max normalization. Metrics use the saved uint8 masks.
The selected images are qualitative examples, not a representative benchmark.
Selection notes and execution records live in `analysis/isnet_leave_one_out/`.

Completed the CPU run for all 60 image/checkpoint combinations. Verified ten
readable comparison panels, 60 native-size grayscale prediction masks, 60 metric
rows, all four test folds, and exclusion of Skin checkpoints. Visually inspected
the mosquito panel and combined overview. Script syntax, CLI help, and the
100-character line limit checks passed.

### IS-Net ablation labels and aligned detail crops

Corrected the prediction figure labels to describe which augmentations were
ablated: `IS-Net-DIS` displays as `IS-Net-none` first, while `IS-Net-all` remains
last and means all augmentations ablated. Stored checkpoint paths, mask folders,
and CSV checkpoint keys retain their original names. Replaced the four
architecture captions' user-example prefixes with descriptions of their
segmentation challenges.

Added one fixed detail region per selected image, marked by red rectangles in
all full panels and enlarged directly below each image, ground truth, and
prediction. Each model uses identical native-resolution crop coordinates,
recorded alongside display labels in the manifest. The overview also includes
these crop rows. Added `--render-only` with saved-selection and metric checks
so figure changes reuse all 60 masks without rerunning inference. Full panels
use display thumbnails to reduce rendering memory; native masks and enlarged
crop data are preserved.

Regenerated all ten panels and the overview from saved predictions. Verified the
first/last display labels, all ten descriptions and valid crop regions, readable
figure dimensions, Python syntax, and the line-length limit. Visually inspected
the gas-station panel and full revised overview for crop alignment and rendering.

### DIS comparison between IS-Net and our model

Added `scripts/compare_dis_models.py`, comparing `IS-Net-none` (stored under
`IS-Net-DIS`) and `IS-Net-all` with our DIS model on the same ten images and
shared red-box detail crops as the augmentation comparison. Figures, metrics,
and provenance go under `figures/DIS5K/model_comparison/`. The editable
`OUR_CHECKPOINTS` list contains `(Path, display name)` tuples. Both initial
entries use `checkpoints/baseline_dis/best.pt`, which represents all augmentations
ablated; the prospective none column is explicitly labeled as a placeholder.
Changing that tuple's path and display name adds the completed training result
without changing inference or rendering code. Duplicate paths are recorded.

Our model executes afresh for every entry on every invocation, including the
duplicated checkpoint, and predictions are retained only in memory for rendering.
There is no model-mask cache or render-only mode. Only IS-Net reuses its existing
mask cache, validating source/checkpoint paths and dimensions for legacy imports
and checkpoint size/mtime plus image mtime for subsequent reuse. Missing or stale
IS-Net entries are regenerated. Existing legacy cache provenance lacks weight
hashes, so its initial reuse has that limitation.

Inference runs in eager FP32 with the saved model configuration and ImageNet
normalization. Unlike the current evaluation script's threshold-before-resize
output, our model's sigmoid probabilities are bilinearly resized to native
resolution before uint8 quantization, preserving continuous predictions for the
comparison. No per-image min-max scaling is applied to our model; IS-Net retains
its established min-max normalization. The output documentation states this
postprocessing difference and the limits of hand-picked example metrics.

Completed the CPU comparison: 20 IS-Net cache hits and 20 fresh forwards for our
two configured entries. Verified ten readable panels, the combined overview,
40 metric rows, identical scores for the duplicate checkpoint columns, and no
saved prediction-mask cache for our model. Visually inspected the mosquito
comparison and aligned crops. Python syntax, CLI help, and the 100-character
line limit checks passed. Execution details are in
`analysis/dis_model_comparison/run.log`.

### Skin segmentation comparison with a DIS placeholder

Added `scripts/compare_skin_models.py` to compare only the correct
`IS-Net-Skin-2/isnet.pth` checkpoint with our existing
`checkpoints/baseline_dis/best.pt`, explicitly labeled as a DIS placeholder until
a skin checkpoint is trained. The mistaken `IS-Net-Skin` model is excluded.
Outputs go into `figures/skin/model_comparison/`, as requested.

The initial filenames are 01389.png, 01345.png, 01315.png, 01174.png, 01148.png,
00915.png, and 00476.png. They are paired by identical filenames in the skin
dataset's images/ and masks/ directories, with dimension validation. The selection
can be changed through `IMAGE_FILENAMES` or `--images`; the two checkpoint/path
name tuples are also editable. Zoom regions default to dense ground-truth
boundaries independent of predictions, with shared coordinates across source,
GT, and both models. Optional overrides are keyed by filename so changing or
reordering the selection does not require matching edits to a crop list.

Both models run fresh each invocation without prediction caching. Reused the
existing continuous model inference and red-box plotting helpers, preserving
FP32 eager execution, saved model configuration, and native-resolution comparison
metrics. Our model uses sigmoid probabilities without min-max scaling; IS-Net
retains its original per-image min-max normalization. Each selected image gets
a full-image row and matching enlarged crops underneath, plus an overview,
metrics, and provenance. Documentation explicitly identifies the DIS placeholder
and states that selected examples do not establish dataset-wide skin accuracy.
Selection and execution notes are under `analysis/skin_model_comparison/`.

Completed the CPU run with 14 fresh predictions. Verified the seven requested
filenames in order, correct checkpoint paths, seven readable panels, 14 metric
rows, valid shared crop regions, an overview, and no prediction-mask cache.
Visually inspected the complete overview. Python syntax, CLI help, and the
100-character line limit checks passed.

### Skin comparison display label

Changed the skin comparison's display label from `IS-Net-Skin-2` to
`IS-Net-Skin`, retaining the actual `IS-Net-Skin-2/isnet.pth` checkpoint path.
Updated the script's generated usage notes to use the same display label.
Regenerated the seven comparison panels and overview through fresh inference,
consistent with the comparison script's no-cache behavior.

### Additional skin comparison example

Added `01404.png` to the default skin comparison selection, retaining the seven
existing images in their original order and appending the new pair. The shared
zoom crop is derived automatically from its ground-truth skin boundary. Updated
the selection notes and regenerated panels, overview, metrics, and provenance
through fresh inference for both models, with no prediction caching.

Verified eight readable comparison panels, the updated overview, 16 fresh
predictions and metric rows, and inclusion of the new pair in the manifest.

### Mask-video generation and encoder deep dreaming

Added `scripts/mask_video.py` to generate continuous grayscale foreground
probability videos and `scripts/deep_dream_video.py` to dream from mask videos.
Both default to `checkpoints/baseline_dis/best.pt`, use the saved model input
resolution and training ImageNet normalization, process the entire video by
default, and accept `--test` to limit decoding to the first 20 frames. The dream
script converts each mask to grayscale, seeds three RGB channels, and performs
normalized gradient ascent on a selectable encoder feature level. Model weights
are frozen during dreaming; only image pixels are optimized.

Shared FFmpeg/FFprobe helpers decode PNG frames into a temporary directory,
transform one frame at a time, and encode silent H.264 MP4 output. This bounds
frame memory independently of duration, while temporary disk usage scales with
video length. Output uses the source average frame rate unless `--fps` is given;
variable-rate timing is normalized, and odd frame dimensions receive padding.
Existing output files are rejected. Temporary files are cleaned up on failure.
Dream frames are independent, so temporal flicker remains a limitation, and
backpropagation can need substantially more VRAM than mask inference.

Validated with five CPU unit tests using a tiny differentiable model and mocked
FFmpeg calls, covering mask probabilities and dimensions, increasing dream
feature energy without parameter gradients, full-video and 20-frame command
construction, rational frame rates, argument defaults, and temporary-directory
cleanup after success and transformation failure. Syntax and 100-character line
checks passed. Neither video CLI, actual checkpoint inference, nor an end-to-end
FFmpeg video pipeline was run, as requested.

### Recurrent DIS and skin comparisons

Added a recurrent column after each of our single-pass columns in the DIS and
skin comparison scripts. Each pair shares the checkpoint configured in its
existing tuple, so the DIS none placeholder and the skin placeholder currently
use baseline_dis/best.pt. Recurrent inference calls evaluate_recurrent.py with
its configured refinement settings and a 4096-pixel output. Both modes use
sigmoid probabilities resized to the original image dimensions for display and
metrics. Each mode runs fresh. The selected images, shared zoom crops, and IS-Net
cache behavior carry through to the expanded figures.

Regenerated both comparisons on the GTX 1650 Ti after the user authorized GPU
use. Verified ten DIS panels and 60 metric rows, eight skin panels and 24
metric rows, both overviews, and matching checkpoint paths for each recurrent
and single-pass pair. CUDA execution logs are in the two comparison analysis
folders.

### DIS recurrence limited to Ours-none

Removed the Ours-all recurrent column because only Ours-none will be fine-tuned
for recurrence. The DIS comparison now takes an explicit recurrence flag per
checkpoint entry and gives the Ours-none recurrent variant its own editable
path for the future fine-tuned checkpoint.

Regenerated on CUDA and verified all ten panels, the overview, and 50 metric
rows with Ours-none as the sole recurrent entry.

### Smallest wind turbine crop

Moved the shared wind turbine zoom to the smallest turbine on the left.
Regenerated and verified the IS-Net ablation and DIS comparison panels and
overviews with the revised crop coordinates.

### Bound recurrent evaluation source-image VRAM

Investigated the repeatable full-DIS evaluation OOM near index 517. The paired,
sorted test sequence contains an 8800 by 7467 watch image at zero-based index
517, requiring about 752 MiB per float32 RGB tensor. Recurrent prediction
previously uploaded the original image and retained full-resolution RGB and
normalization temporaries on CUDA, making peak memory depend on source size.
Recorded neighboring image dimensions in analysis/recurrent_vram/source_dimensions.json.

Moved original-image conversion, normalization, and bilinear resizing to CPU.
Only core-resolution and current-pass-resolution RGB now reach the model device.
Normalize the CPU source in place after preparing the core, resize each pass
directly from that source, and avoid copying RGB again when refinement already
receives its working resolution. This preserves the sampling scheme across
multiple passes while trading CPU work and host memory for bounded RGB VRAM.
CPU and CUDA interpolation can differ slightly numerically.

All 13 recurrent evaluation and recurrent training tests passed on CPU, including
a regression checking that native-resolution tensors are never transferred and
that both refinement passes receive the expected normalized pixels. The image
size explains a plausible deterministic memory spike, but CUDA peak memory and
a full-dataset evaluation have not been measured after this change.

### Helmet example in the DIS comparison

Added the helmet image at the explicit absolute path
`/home/samuel/ai_data/DIS5K/DIS-TE1/im/1#Accessories#4#Helmet#6024120333_62441a36ae_o.jpg`
to the DIS model comparison, with its matching ground-truth mask. The DIS script
extends the shared ablation selections with this image and a common crop around
helmet vents and padding. The filename is preserved literally in the script.

Regenerated the DIS comparison on CUDA. Verified eleven selections, 55 metric
rows, the new helmet panel, and the updated overview with the exact image path
recorded in the manifest.

### Separate skin validation and test splits

Kept the first 1134 sorted skin pairs reserved for the existing training set.
Updated all four evaluation scripts to share selection of the next 142 pairs
(`[1134:1276]`) for validation and the following 142 (`[1276:1418]`) for test,
replacing the previous combined holdout slices. Skin evaluation defaults to test;
set `SKIN_VALIDATION=True` in `evaluate.py` for baseline, recurrent, and tile-budget
evaluation, or independently in `evaluate_isnet.py`. Existing DIS validation
selection still takes precedence. Both benchmark scripts now default to the skin
test bounds; pass `--skin-start 1134 --skin-stop 1276` for validation.

Verified the actual 1418 paired files produce two disjoint 142-image holdouts
without overlap with the training prefix. All 20 existing IS-Net, tile-budget,
and recurrent evaluation tests passed on CPU. Training scripts were unchanged.

### Dynamic P256 coverage evaluation

Added evaluate_dynamic_budget.py with a global edges/positive policy. Positive
P256 logits define foreground; edges use its one-pixel inner boundary with
outside-image background. Each policy selects exactly the tiles intersecting
its mask and refines those tiles in bounded chunks, including zero-tile images.
Reused the fixed-budget evaluator's dataset selection and baseline quality metrics.
Added scripts/count_dynamic_flops.py to sweep every integer K on meta tensors
and persist artifacts/dynamic_budget_flops.json with configuration validation.
Evaluation reports mean, median, all tied modes, minimum and maximum lookup FLOPs.
Counts use PyTorch-supported arithmetic with MAC=2, excluding preprocessing,
selection, metrics and unsupported elementwise/memory operations.

Fixed dynamic-budget checkpoint and FLOP artifact paths to resolve relative to
the project root instead of the launching working directory. This allows the
FLOP counting script to run from scripts/ and keeps both programs pointed at
the same persistent lookup. Absolute configured checkpoint directories remain
supported.

Removed checkpoint loading from the dynamic FLOP sweep: arithmetic counts depend
on architecture and tensor shapes, not trained weights. The sweep now constructs
ModelConfig and an untrained model with pretrained encoder loading disabled,
using the same architecture flags and defaults as root flops.py. It retains the
chunked dynamic-evaluation compute path and meta-tensor counting. Evaluation
still validates the artifact configuration against its checkpoint configuration;
nondefault architectures require matching sweep flags.

Made dynamic evaluation dataset selection independent of evaluate.py and
 evaluate_tile_budget.py settings. Added local SKIN_DS, SKIN_VALIDATION,
DIS_VALIDATION, DIS_QUICK and DIS_FOLD globals with baseline precedence and
shared skin split handling. Default selection now matches evaluate.py's DIS
test selection. Added local CHECKPOINT_DIR and load best.pt through the shared
baseline loader using the same path convention as the other root evaluators.
The FLOP artifact remains anchored to the project root.

Changed dynamic evaluation output to match evaluate.py's labeled metric lines,
precision, and adaptive/mean/max formatting. FLOP statistics now use labeled
mean, median, mode, min and max lines with thousands separators instead of a
raw dictionary. Tied modes remain explicitly listed and counts retain their
per-image supported-arithmetic definition.

### Augmented training loss explosion audit

Inspected the latest augmented log against the base run, routing gradient paths,
learning-rate schedule and IS-Net augmentation results. Saved epoch summaries and
a diagnosis in analysis/augmented_loss_explosion/. Identified a 25-fold increase
in updates per epoch with delayed decay and a joint router/segmentation loss
spike at logged epoch 17. Recorded recovery experiments and causal uncertainty;
training configuration and model code were not changed.

### Recurrent dynamic tile budgets

Added RECURRENT (default False), OUTPUT_IMAGE_SIZE and RESOLUTION_STEPS to the
dynamic evaluator. Recurrence follows evaluate_recurrent.py's increasing
resolution schedule, cached projected core features, halo patch sampling and
chunked frozen refiner. Each additional pass reapplies the chosen edges/positive
coverage policy to the preceding prediction upsampled to the target resolution.
Original-resolution RGB is retained for recurrent detail rather than enlarging
the core input. Encoder and decoder run once. FLOP summaries add once-per-image
semantic/context projections and supported arithmetic per recurrent tile,
counted on meta tensors; sampling and other unsupported bookkeeping remain
excluded under the existing count definition. Verified syntax and synthetic
positive/edge allocation, correction placement and zero-selection behavior.

Removed duplicate dynamic evaluator globals introduced by replacing both MODE
assignments during the recurrence edit. The duplicate RECURRENT=False had
silently overridden RECURRENT=True. Preserved recurrence enabled, the existing
effective positive coverage mode, 4096 output and one resolution step. Dataset
and baseline_dis checkpoint selections were left unchanged. AST inspection
confirmed each annotated global is defined once; imported settings were checked.

### Logits-only inference benchmark

Changed benchmark.py to request logits-only output for eager and compiled runs.
Previously, indexing the full forward dictionary still timed refinement-mask
folding and routing diagnostics in eager mode. Added an opt-in logits_only
forward argument that skips those allocations and operations while preserving
the default training/evaluation outputs. Intermediate decoder predictions remain
because the final logits depend on them. Auxiliary training computations are
rejected in logits-only mode. CPU regression checks confirm bitwise-identical
logits for zero, one and all selected tiles, and verify that only the correction
canvas is folded. No GPU speedup measurement was performed.

### SwinV2 inference source audit

Inspected the installed PyTorch 2.10/Torchvision 0.25 SwinV2 implementation and
project encoder. Recorded findings in analysis/swinv2_inference_audit/REPORT.md.
No missing core V2 operation was identified. Found repeated inference-only
position-bias computation, shift-mask construction and effective QKV-bias
preparation, plus explicit attention arithmetic instead of a direct SDPA call.
Documented cache invalidation and SDPA equivalence requirements. Compiler fusion,
GPU backend eligibility and speedups remain unmeasured; model code was unchanged.

### CPU FP32 benchmark cases

Added CPU FP32 eager and compiled cases to benchmark.py's default run alongside
available CUDA cases. CPU remains FP32 regardless of the CUDA precision selection.
Explicit --device cpu and --device cuda retain single-device execution, and the
default falls back to CPU when CUDA is unavailable. Results and speedup lookups
now include the device so CPU and CUDA FP32 results cannot overwrite one another.
Updated README usage and noted the additional runtime of full-dataset CPU runs.
Validated CLI help and four mocked device/precision selection configurations;
full dataset timing and actual compilation were not run for this change.

### CPU Inductor compilation and refinement correctness

Investigated the SwinV2 CPU compiled benchmark failure on PyTorch 2.10. Generated
C++ used a vector blend operation on a scalar float, matching upstream issue
179135. Added per-model CPU compiler options and CLI overrides: cpp.simdlen=1
avoids the invalid vector code, and max_fusion_size=1 avoids a separate sparse
refinement output mismatch exposed by numerical checks. Scalar code generation
alone compiled but differed from eager logits by up to 3.325 on the trained
checkpoint. Fixed routing and component isolation ruled out routing ties;
disabling in-place buffers did not fix the mismatch. The exact faulty fusion
remains unidentified. These conservative defaults reduce CPU optimization and
are printed so their performance limitations are visible. CUDA compilation and
eager execution are unchanged. Updated README usage and retained scripts, logs
and results in analysis/cpu_compile_workaround/. The complete 64x64 fixed-routing
model passes at rtol=1e-4/atol=1e-5 with maximum error about 1.2e-6 and identical
repeated compiled output.
The trained best.pt checkpoint also passes at its configured 1024x1024 resolution
with normal score routing, maximum absolute logit error 1.72e-5, the same relative
and absolute tolerances, and identical repeated compiled output. These synthetic
input checks do not establish dataset-wide accuracy or CPU speedup.

### CPU benchmark RAM reporting

Replaced the CPU benchmark's GPU-memory-unavailable message with relevant process
RAM statistics from Linux /proc/self/status: resident set size after warm-up and
inference, and the process-lifetime resident high-water mark. Clearly labeled
phase readings as snapshots and the high-water mark as cumulative across earlier
cases, including retained allocations and excluding compiler subprocess memory.
Reads occur outside timed forwards and introduce no sampling thread or additional
dependency. CUDA allocated/reserved peak reporting remains unchanged. Updated the
README and added checks for live CPU RSS readings and separate CPU/CUDA output.

### Visual inspection tile selection modes

Added a global MODE setting to visual_inspect.py with edges, positive, and static
options so dynamic-budget coverage policies can be inspected visually. Static is
the default and preserves existing score routing. Dynamic modes reuse the
evaluator's tile selector for the core and each optional recurrent pass, normalize
inputs as in the dynamic evaluator, refine in bounded tile batches, and display
the final pass's selected tiles. Dynamic selection is not capped by the static
refinement fraction and can increase inference work substantially. CPU smoke
checks on a 64-pixel model matched dynamic evaluator logits exactly for both
coverage modes with and without a 128-pixel recurrent pass. Also checked both
static paths, inspection output shapes, invalid-mode rejection, and syntax.
Full-resolution checkpoint inference and GPU timing were not run.

### ONNX GPU library preloading

Changed GPU ONNX Runtime library preloading to explicitly use directory="" so
CUDA/cuDNN libraries are searched in NVIDIA site-packages, addressing reported
CUDA/TensorRT loading trouble. The shared loader covers precision benchmarks,
runtime benchmarks, real-image validation and static TensorRT benchmarks. It now
loads TensorRT libraries only when requested, allowing CUDA-only speed tests
without TensorRT Python packages. Updated static quantization, CUDA calibration,
QAT benchmarking and the main exporter's GPU benchmarks to use the same explicit
preloading search. Precision workers preload before provider availability checks.
Added mocked regression checks for the NVIDIA wheel search, CUDA-only operation
without TensorRT, and CUDA-before-TensorRT loading order. Host GPU compatibility
and a full performance sweep were not tested; preloading cannot fix missing or
incompatible installed libraries.
The two preloading tests and two precision-conversion tests passed. The existing
static-quantization test module could not import because this environment's ORT
does not expose load_tensors_data from onnxruntime.quantization.calibrate.

Added flops_schemes.py to report static recurrent allocations as Dense FLOPs,
Refiner at 1024, and Refiner at 4096 without encoder/decoder stage breakdowns.
The script accepts the architecture flags from flops.py and a tile fraction,
uses the core's minimum-one quota, and rounds the recurrent quota upward.
Dense work includes repeated cache projections from evaluate_recurrent; the
4096 row includes the selected patches' detail stem with its extra context.
Counts use meta tensors and PyTorch-supported arithmetic (MAC=2), excluding
routing, sampling and unsupported operators. The default 0.1875 smoke run
completed: 273.423, 147.485, and 2424.475 GFLOPs respectively.

Extended flops_schemes.py with Total FLOPs for the complete recurrent refiner
scheme, summing dense work and both refinement passes before rounding.
Verified the default tile fraction reports 2845.384 GFLOPs total.

### Recurrent PyTorch CUDA benchmark

Added benchmark_recurrent.py to measure the checkpoint core pass and subsequent
resolution passes in FP32, FP16 autocast, and static FP16. The benchmark reuses
the recurrent evaluator's core and sparse refinement, and reports synchronized
latency, throughput, and CUDA allocator peaks. All prepared RGB resolutions
are resident on the GPU before timing, so allocator peaks include those inputs.
Static FP16 casts sampling grids to match the sampled features. The benchmark
was left unrun as requested.

### CUDA benchmark compilation scope

Restricted CUDA compilation to the encoder after the compiled FP32 benchmark
requested a 3 GiB allocation on a 3.63 GiB GPU. Both benchmarks label this case
as compiled encoder and still time the complete inference path. Added the
compiled encoder option to the recurrent benchmark and made its first-200-image
limit configurable. The non-recurrent benchmark accepts the same limit option
and defaults to the full selected split. GPU memory and timing remain unverified.

### Recurrent skin comparison

The skin comparison displays IS-Net-Skin, Ours, and Ours recurrent. Both Ours
columns use `checkpoints/skin/best.pt`, with the current weights serving as a
placeholder for recurrent inference. The recurrent column uses the same
resolution and refinement settings as the DIS comparison. A CPU run on
`01389.png` verified the figures, three metrics rows, and checkpoint provenance.

The recurrent skin entry now loads `checkpoints/skin_recurrent/best.pt`
through its own checkpoint setting. The separate file was seeded with a
byte-for-byte copy of the current skin checkpoint so recurrent weights can be
replaced independently.

### DIS5K tile-budget sweep figures

Added `scripts/plot_dis_k_sweep.py` to compare the Baseline, Augmented, and
Trained Recurrent sweeps on DIS5K TE1-4. It writes separate F-max and HCE plots
with UDUN and both BiRefNet reference marks to `figures/DIS5K/k_sweep/`.

Expanded the DIS5K K-sweep script to read all 12 segmentation metrics from
the three TE1-4 tables in `RESULTS.md`. It now exports PNG only and draws the
supplied dashed benchmarks on the six metrics with reference values.

Added dashed SwinT and SwinL reference lines for adaptive and mean F and
adaptive and max E. The authors' combined DIS-TE logs match the six previously
supplied benchmarks for the same checkpoints. UDUN values for those four
variants and reference values for both mIoU metrics remain unverified.

Updated the DIS5K reference baselines to use the best non-BiRefNet result per
metric in the paper's combined test split table. FP-DIS leads on S-measure,
mean E, and MAE. UDUN leads on weighted F and HCE, and ties FP-DIS on max F at
the reported precision. The SwinT and SwinL high marks still use the
checkpoint results for the corresponding metrics.

### FP32 TensorRT export audit

Added a native TensorRT engine inspector and CUDA-event profiler under
`analysis/tensorrt_export_audit/` to identify export opportunities beyond the
existing SwinV2 specialization and geometry folding. Re-exported the canonical
DIS checkpoint at batch one and K=128. The audit uses GPU-resident FP32 inference
and checks logits against the original PyTorch forward. Candidate rewrites cover
decoder gate projection before resize, selected-only halo gathering, refiner
projection by input source, decoder layout, tile-major correction writes,
affine epilogues, and preserving GroupNormalization. The audit records the
arithmetic and memory tradeoffs of each change.

Native TensorRT 10.16.1.11 measured 293.45 ms median CUDA-event time on the
GTX 1650 Ti over 30 GPU-resident forwards. The engine passed the FP32 logit
check with maximum absolute error 3.05e-5 and zero binary disagreements.
The 515-layer profile shows convolution epilogue fusions and refiner residual
kernels that combine arithmetic with layout conversion. Refiner convolutions
accounted for 53.50 ms, while the three decoder gate convolutions accounted
for 1.01 ms combined. The profile prioritizes a refiner layout/GEMM trial.
An untimed eager check of the gate and gather changes preserved routing and
the binary mask on the seeded input. The candidate exports have no measured
speedups yet. Saved the layer inspector output, per-layer times and individual
CUDA event samples in the audit folder.

### Canonical K=192 FP32 NCHW runtime comparison

Re-exported the canonical DIS checkpoint at K=192 and compared the naive ONNX
export with the existing cached Swin and geometry-folding path. Kept NCHW model
and graph inputs. Fresh CUDA-only median time was 753.83 ms for eager PyTorch,
636.35 ms for naive ORT CUDA EP, 622.71 ms for optimized ORT CUDA EP and
335.24 ms for native TensorRT on the same optimized ONNX graph. All runs passed
the seeded FP32 logit check with zero binary-mask disagreement. Historical
K=192 TensorRT EP timings show no material gain from cached or SDPA export
specialization.

The existing export passes reduced CUDA EP latency by 2.1% and removed 30 CPU
node assignments. CUPTI captured 977, 1,042, 989 and 447 launches, respectively,
with summed CUDA kernel durations of about 751, 633, 620 and 329 ms. TensorRT's
advantage persists in actual kernel time. The engine shows fused convolution
activation and scaled-residual epilogues, fused GEMM bias, generated kernels
across normalization and layout operations, and selected FP32 NCHW convolution
and Turing SGEMM tactics. Saved the comparison, CUDA traces, inspector output
and reproduction commands under `analysis/tensorrt_k192_comparison/`.

### Portable FP32 ONNX folds at canonical K=192

Tested standard ONNX folds for the existing NCHW path to measure how much of the
CUDA EP to TensorRT gap could be closed by reducing the graph's arithmetic and
intermediate tensors. Trimmed late refiner halos using the remaining receptive
field, folded residual scales into pointwise convolution weights and biases,
and moved the decoder gate projections before resize. This reduced counted
Conv/Gemm/MatMul work from 420.12 to 403.89 GFLOPs and CUDA EP median time from
621.16 to 606.00 ms on GTX 1650 Ti.

Split native, coarse/semantic and context projections at their respective
spatial resolutions, tried reducing the final depthwise padding, and benchmarked
direct selected-patch gathering. The lowest arithmetic variant used 399.10
GFLOPs and took 600.52 ms. The fastest measured variant used 399.29 GFLOPs and
took 598.18 ms with selected gathering, 3.70% below the CUDA EP baseline. That
closes about 8% of the gap to the prior 335.24 ms TensorRT engine. An independent
trace showed 597.32 ms of summed CUDA kernel time for that variant versus
617.84 ms for the baseline. The Luna-researched SwinV2 stride-2 patch merging
rewrite kept MACs equal and measured 620.91 ms, so it showed no material gain.

All CUDA cases passed the seeded FP32 logit check with zero binary-mask
differences and full CUDA EP placement. ORT raised a host allocator error on
session teardown after inference. The runner preserves the validated samples
before closing the session. The experimental exports, static operation counter,
results and reproduction commands are documented in `analysis/onnx_fp32_folding/`.
Untimed CPU EP checks also matched baseline thresholded masks on three real
DIS-TE1 images for all six variants, with worst absolute logit error 1.02e-4.

### CUDA EP kernel attribution after FP32 folding

Captured the fastest K=192 selected-gather export with simultaneous ORT node
and CUPTI tracing. Correlated 1,005 GPU launches with their ORT node windows,
accounting for 594.62 ms of CUDA kernel time. Convolution accounted for
241.81 ms and matrix multiplication for 129.73 ms. The refiner was about
198 ms including tile-shaped work, and SwinV2 was about 190 ms, of which
112.86 ms came from Gemm. Refiner residual pointwise convolutions took
78.45 ms and P256 decoder depthwise convolutions took 46.66 ms. Saved the
capture and attribution method under `analysis/cuda_ep_kernel_profile/`.

### SwinV2 latent factorization accuracy screen

Screened LittleBit-inspired factorization of the SwinV2 MLP projections on
24 paired, seeded DIS-TE1 images at K=192. The dense checkpoint scored 0.72075
mean IoU@0.5. FP32 SVD on the last two stages at 62.5% rank scored 0.71755 and
removed 3.61M weights and 16.91 GFLOPs. Tile overlap averaged 84.81%, and two
images lost more than five IoU points. Factoring all MLPs at 62.5% rank saved
25.37 GFLOPs and scored 0.70873. At 50% rank it scored 0.53159. The
LittleBit-style binary primary/residual initialization without QAT scored
0.15056, making it a poor direct replacement. The sweep used actual two-layer
FP32 factor pairs and did not measure latency. Saved the script, per-image
results and interpretation under `analysis/swinv2_latent_factorization/`.

### SwinV2 factorization latency and future accuracy work

Confirmed the rank screen used `checkpoints/baseline_dis/best.pt`, whose hash
differs from the root checkpoint. Added all-stage 62.5%-rank fine-tuning and
larger SwinV2 DIS variant evaluations to `FUTURE_IDEAS.md`. Re-exported the
late-stage and all-stage FP32 factors with the existing NCHW selected-gather
folds. At K=192, CUDA EP medians for dense, late-stage and all-stage were
598.45, 589.23 and 584.72 ms. Native TensorRT medians were 327.99, 323.83 and
321.76 ms. Each of the six cases passed the numerical check against its own
eager reference with zero mask disagreement. CUDA EP samples were saved
before the recurring host allocator teardown error. Reproduction details
and profiles are under `analysis/swinv2_factorized_latency/`.

### NHWC baseline on the original dense K=192 ONNX export

Compared channel-last layout modes on the canonical DIS FP32 graph using only
the established compatibility preprocessing. CUDA EP's NHWC preference changed
the median CUDA interval from 635.07 to 808.31 ms, a 27.28% regression. The
runtime graph rewrote 99 convolutions and inserted 60 host/device copy nodes.
TensorRT linear and verified HWC bindings measured 334.03 and 334.46 ms.
Corresponding compute tactics matched. All four runs reproduced the seeded
reference mask. The CUDA EP NHWC process hit its allocator teardown error
after saving the complete measurements. Saved profiles and reproduction
commands in `analysis/onnx_nhwc_baseline/`.

### NCHW pointwise MatMul and InstanceNormalization trials

Tested two independent, weight-preserving rewrites on the folded canonical
K=192 FP32 graph. Replacing the first refiner block's two pointwise
convolutions with NCHW MatMul changed CUDA EP from 596.21 to 600.29 ms and
TensorRT from 328.32 to 331.63 ms. The TensorRT rewrite separated GEMM from
the bias and activation or residual epilogues. Lowering the two detail-stem
GroupNorms via InstanceNormalization reduced CUDA EP to 591.11 ms and was
effectively flat on TensorRT at 327.85 ms. All timed cases matched the synthetic
reference mask. The untimed real-image CPU check matched exactly for MatMul.
InstanceNormalization exceeded the logit tolerance on one of the three
images, with one thresholded pixel changing. Scripts and results are under
`analysis/onnx_nchw_operator_trials/`. The rewrites are experimental.
On CUDA EP the InstanceNormalization rewrite also matched all three real-image
baseline masks, with maximum absolute logit difference 3.34e-6.

### Combined weight-preserving FP32 CUDA EP export

Combined the selected-patch gather and previous export folds with the low-
resolution context addition, live-region depthwise convolutions, and the
detail-stem InstanceNormalization lowering. On the canonical DIS K=192
NCHW graph, original, previous selected-gather, combined without the
normalization change, and full-stack CUDA EP medians were 633.77, 596.42,
590.81, and 584.38 ms, respectively. The full stack saved 49.39 ms (7.79%)
against the original and reduced counted Conv/Gemm/MatMul work from 420.12
to 399.10 GFLOPs. All variants reproduced the seeded eager mask. The full
stack and its pre-normalization control matched all three real-image CUDA
EP masks. The final graph, samples and reproduction commands are in
`analysis/onnx_fp32_combined/`.

### Default optimized FP32 ONNX preset

Promoted the measured CUDA EP stack to the named optimized export preset in
`onnx_perf/`. The canonical artifact is `onnx_perf/optimized.onnx`, built from
the baseline DIS checkpoint with static NCHW FP32 input and K=192. Added
`export_onnx.py --preset optimized` and `python -m onnx_perf.optimized_export`
as regeneration entry points. The preset shares its folds with the experiment
runners, and the original exporter remains the baseline preset. Regeneration
produced a byte-identical ONNX file to the 584.38 ms benchmark artifact.

### FP16 SwinV2 with a statically quantized decoder

Exported `onnx_perf/optimized_fp16_int8.onnx` from the default optimized
K=192 graph. The SwinV2 section is FP16 with FP32 feature boundaries.
Calibrated signed QDQ for 67 decoder Conv and two Gemm nodes using 24 DIS-TR
images. CUDA EP median latency increased from 583.44 to 985.80 ms. ONNX
size fell from 232.85 to 117.62 MiB and session peak NVML memory from 634 to
252 MiB. Peak inference memory stayed near 2,170 MiB. The decoder retained
floating-point compute with Q/DQ and 69 CPU bias dequantizations. Mean
IoU fell from 0.6766 to 0.4563 on 12 paired DIS-TE1 images. A standalone
FP16 encoder control scored 0.6767 at 933.96 ms and peaked at 3,522 MiB
during inference. Saved the calibration provenance, timings, NVML samples,
placement, and accuracy results in the mixed precision audit.

### Selective INT8 SwinV2 MLPs with INT8 decoder

Added signed static QDQ for the 16 late-stage SwinV2 MLP Gemms and the
same 69 decoder Conv/Gemm targets, retaining FP32 elsewhere. CUDA EP
median was 641.69 ms versus 583.44 ms for optimized FP32. The graph
decreased from 232.85 to 180.56 MiB, with sampled inference peaks of
2,168 versus 2,170 MiB. Mean IoU was 0.4595 versus 0.6766 on the same
12 DIS-TE1 images. An encoder-only control at the same scales ran in
592.90 ms and scored 0.6664, localizing most of the quality loss to
adding decoder quantization. CUDA EP retained floating-point Conv/Gemm
and placed 85 bias dequantizations on CPU in the combined graph. Saved
the export as `onnx_perf/optimized_selective_int8.onnx`, with measurements
and reproduction commands in the mixed precision audit.

### Local mixed-precision web demo

Added `web_demo/` with a loopback-only ONNX Runtime server, upload and mask
preview UI, sample image, and the bundled FP16 SwinV2 / statically quantized
INT8 QDQ decoder graph. It uses the trained graph's 1024×1024 preprocessing,
then returns an original-size binary PNG. Verified the sample inference
endpoint on CPU and CUDA and checked malformed-image handling. The demo
documents the calibration artifact, runtime setup, and decoder fallback.
The CUDA browser preview completed the sample and exposed the PNG download.
The CPU sanity check was functional but took about ten minutes, so the demo
defaults to CUDA and documents the observed CPU latency.

### Browser-side mixed-precision demo for GitHub Pages

Replaced the demo's Python inference endpoint with ONNX Runtime Web in a
browser worker. Bundled the matching runtime files and a lossless 55 MiB
gzip model asset suitable for static GitHub Pages hosting. Added a manual
Pages workflow that checks the exact decompressed graph checksum. Verified
end-to-end single-threaded WASM mask generation and a 1000×750 PNG download
in the browser. The preview environments lacked WebGPU with shader-f16.

### Browser demo title and image size limit

Named the page SparseBoundarySegmenter, updated its subtitle, and removed
the 24-megapixel check from browser preprocessing.

### DIS demo sample and mask verification

Updated the site subtitle to identify the DIS checkpoint and bundled a
resized copy of `example/20250104_142720.jpg`. Compared the browser mask
with native CUDA EP masks for the same mixed-precision ONNX graph and the
optimized FP32 graph. The mixed graph reproduced the visible edge and
background artifacts on both runtimes. Browser-to-native mixed mask IoU
was 0.902, versus 0.767 for browser-to-FP32. Saved images and the native
check under `analysis/web_demo_output_check/`.

### Browser demo with the FP32 decoder

Switched the static bundle to the previously evaluated FP16-encoder/FP32-
decoder graph. Used a new model URL and updated the Pages checksum and
reproduction instructions. Browser WASM inference produced a 1000×750 mask
that differed from the native FP32 reference by 10 pixels, down from 21,219
pixels with the INT8 decoder. The browser test recorded no upload requests.

### GitHub Pages project-site setup notes

Documented the demo's project-site URL under samhaswon.github.io and
verified the bundled model checksum used by the manual Pages workflow.
The local project has no GitHub remote configured.

### GitHub Pages demo landing page

The published project site initially served the repository README from its
branch. Switched Pages to GitHub Actions and ran the demo deployment so the
project URL serves the browser demo. Added the project URL to the repository
README and corrected it in the demo documentation.

### Browser demo styling

Bundled the main site's stylesheet and favicon in the demo and reused
its navigation, typography, light and dark palettes, and button styles.
Kept the preview layout responsive and used links back to the main site
from the project Pages subpath.

Removed the navbar from the browser demo while retaining the main site's
stylesheet and favicon.

The browser demo now reports why it fell back to WASM CPU mode, including
missing worker WebGPU support, adapter selection failures, missing FP16
shader support, and ONNX Runtime WebGPU initialization failures.
