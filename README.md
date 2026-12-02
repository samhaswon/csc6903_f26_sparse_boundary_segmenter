# Sparse Boundary Segmenter, first prototype

[Open the browser demo](https://samhaswon.github.io/csc6903_f26_sparse_boundary_segmenter/).

This prototype targets binary segmentation at a fixed base resolution (1024 by default).
It intentionally avoids deformable convolution and custom sparse kernels.

The default SwinV2-T encoder now has a selectable MIT EfficientViT-B2 alternative.
See [encoder configuration, checkpoint provenance, and validation](ENCODER_COMPARISON.md).

Architecture:

- torchvision SwinV2-T encoder with pretrained local weights and 1/4 through 1/32 features
- full attention over the 32x32 decoder seed at 1024 input, followed by a residual MLP
- deep supervision at 1/32, 1/16, 1/8, and 1/4
- learned tile-routing head
- half-resolution detail-proposal head used only for tile routing
- native-resolution shallow detail stem
- expensive final refinement only on a bounded fraction of 32x32 output tiles
- local SDPA inside the selected tile refiner

Training uses BF16 autocast, TF32, AdamW, gradient accumulation, and encoder activation checkpointing.
The default dataset layout is `./images/` and `./masks/`; paired files must have identical names.
Inputs use ImageNet mean/std normalization. The encoder starts frozen, then training enables Swin
stage 4 and stages 3-4 at the epochs configured near the top of `train.py`. Pretrained weights are
auto-discovered when `pretrained_weights/` contains one checkpoint, or may be set explicitly with
`PRETRAINED_WEIGHTS_PATH`. Set `RESUME_CHECKPOINT` to resume the full model and optimizer without
reloading the pretrained classifier checkpoint.

The SwinV2-T checkpoint used can be downloaded from [here](https://github.com/SwinTransformer/storage/releases/download/v2.0.0/swinv2_tiny_patch4_window8_256.pth).

EfficientViT checkpoints can be found [here](https://huggingface.co/han-cai/efficientvit-seg/tree/main).

Run FLOP accounting:

```bash
python flops.py --size 1024 --refine-fraction 0.125
```

New `ModelConfig` instances enable one bottleneck attention block by default through
`bottleneck_attention_blocks=1`. The block follows the 768-to-112 seed projection and
uses four heads, pre-normalization, an expansion-four MLP, and residual scales initialized
to `1e-4`. Set `bottleneck_attention_blocks=0` to use the earlier decoder architecture,
or pass `--bottleneck-attention-blocks 0` to `flops.py` for its compute baseline.

Old checkpoint configurations lacking this field retain zero blocks and load strictly.
Resuming those checkpoints therefore keeps their original architecture. Adding attention
to a legacy checkpoint requires explicit configuration replacement and initialization of
the new block, with a fresh optimizer for fine-tuning. The CUDA profiling script performs
this model-weight upgrade with checks that only the new block's weights are missing:

```bash
.venv/bin/python profile_bottleneck_attention.py --iterations 30
```

It compares full GPU forward latency with and without the new block using shared weights,
five real DIS-TE1 inputs, FP32 eager execution, and alternating measurement order. It also
records FLOPs, parameter counts, allocator peaks, isolated block latency, and a gradient
check in `analysis/prev_8_augmented_decoder/bottleneck_profile.json`. This is a cost profile;
the initialized attention weights have not been trained for segmentation accuracy.

Export the latest checkpoint to ONNX:

```bash
python export_onnx.py
```

Add `--benchmark` to compare eager FP32 PyTorch against ONNX Runtime CPU, CUDA, and
TensorRT execution providers. Use `--benchmark-warmup` and `--benchmark-iterations` to control
the timing run. Unavailable providers are skipped.

Benchmark synchronized model execution on the complete DIS5K test set (DIS-TE1 through DIS-TE4),
in eager and compiled modes, with FP32 on CPU and all three precisions on available CUDA:

```bash
python benchmark.py
```

Use `python benchmark.py --dataset skin` to benchmark the same skin evaluation slice used by
`evaluate.py`. Override it with `--skin-start` and `--skin-stop`, or select one execution mode with
`--mode eager` or `--mode compiled`. Image loading and preprocessing are intentionally outside the
timed region. Use `--device cpu` for CPU FP32 only, or `--device cuda` for CUDA only.
CPU runs always use FP32; `--precision` selects CUDA precision when both devices run.
The default includes CPU runs, so complete-dataset benchmarking can take considerably longer.
CPU compilation defaults to `--cpu-simdlen 1` to avoid TorchInductor's SwinV2
scalar/vector mask code generation failure. This disables Inductor C++ SIMD
vectorization and can reduce performance; native library operations retain their
own optimizations. CPU compilation also uses `--cpu-max-fusion-size 1` because
larger fused refinement kernels produced incorrect logits in local validation.
These conservative settings limit performance. Use `--cpu-simdlen 0 --cpu-max-fusion-size 64` to test the installed PyTorch defaults after upgrading,
and verify output accuracy before trusting timings. CUDA compilation is unaffected.

Benchmark IS-Net in eager and compiled PyTorch modes on CUDA:

```bash
python benchmark_isnet.py
```

This defaults to batch-one 1024x1024 FP32 inference over all four DIS test folds, using
the checkpoint configured in `evaluate_isnet.py`. Select weights with `--checkpoint`,
DIS validation with `--dataset dis-validation`, or the skin slice with `--dataset skin`.
Use `--max-images 100` for a shorter run, `--mode eager` or `--mode compiled` for one mode,
and `--amp` for BF16 autocast. CUDA is required by default; CPU requires `--device cpu`.
The report includes mean, median, and p95 latency, throughput, and compiled speedup.
Ten warm-up passes include compilation and are reported separately. Timing covers the full
IS-Net forward pass with device synchronization, excluding decoding, preprocessing, transfers,
and mask postprocessing. These numbers measure model execution, not end-to-end mask generation.

Both benchmark scripts report peak GPU memory allocated and reserved by PyTorch in MiB,
separately for warm-up (including compilation) and measured inference in each execution mode.
Peaks include model weights, inputs, outputs, and compiled graph pools. Reserved memory includes
allocator cache retained from warm-up. These are process-local allocator figures, excluding
other programs, the CUDA context, and allocations outside PyTorch. CPU runs in `benchmark.py` instead report resident process RAM (RSS) after
warm-up and inference, plus process-lifetime peak RSS from Linux `/proc/self/status`.
RSS includes model weights, runtime/compiler state and retained allocations. Phase
readings are snapshots, not phase peaks; the lifetime peak includes earlier cases
in the same process and excludes compiler subprocess memory. `benchmark_isnet.py`
continues to report GPU memory as unavailable for CPU runs.

Train:

```bash
python train.py
```

Joint training gradually adds correction-utility ranking while retaining boundary-router BCE.
`UTILITY_START_EPOCH=10`, `UTILITY_FULL_EPOCH=20`, `UTILITY_FINAL_WEIGHT=0.80`, and
`UTILITY_EXPLORATION_TILES=32` live in
`train.py` and are shared by DDP. Zero-based epochs 0 through 10 use the original boundary
loss, epoch 15 uses 60% boundary and 40% utility, and epoch 20 onward uses 20% boundary and
80% utility. These are coefficients, not normalized loss or gradient shares. The
overall router weight stays 0.25. Encoder stage freezing, optimizer groups, and learning
rates are unchanged. Training now selects the normal score-based top 192 tiles, without
the previous ground-truth boundary-selection bonus. Inference selection is unchanged.

Utility is detached `(pixels_fixed - pixels_broken) / 1024`, comparing native, bilinearly
upsampled dense logits with existing corrections. Predictions use logit threshold zero
and masks use 0.5. Pairwise logistic ranking uses absolute utility-gap weights; unequal
positive/negative, positive/neutral, neutral/negative, positive/positive, and negative/negative
pair categories are averaged separately. Equal-utility and neutral/neutral pairs are omitted.
The auxiliary objective uses `router_logit - mean(abs(coarse_logits))`, detaching the
uncertainty term and all utility labels. Segmentation losses still train the full normal
encoder/decoder/refiner path under the existing stage-freeze rules.

Whenever alpha is positive, 32 extra unique tiles are sampled outside the selected set,
eight from each equal rank stratum of the remaining 832 tiles. Their existing refiner runs
under `no_grad()` on detached cached features. These corrections only supply routing labels;
they never enter final logits or segmentation losses. Exploration continues after epoch 20.
This adds 16.7% more refiner patches plus patch-gather overhead during training, without
increasing the 192-tile inference budget. No correction-acceptance gate or dynamic K is added.

Checkpoints store `routing_supervision` settings independently of `ModelConfig`. Resume uses
the saved settings and absolute checkpoint epoch, even if module constants have changed.
Older routing metadata missing `final_weight` uses the current `UTILITY_FINAL_WEIGHT` while
retaining its saved epochs and exploration count. Checkpoints without routing metadata use
current constants. Resuming epoch 95 starts at epoch 96 with alpha=0.8, without restarting
the ramp. An explicitly saved final weight is always restored, including 1.0 for replaying
utility-only experiments. To use a later ramp with a legacy
checkpoint, configure its absolute start/full epochs before the first resumed save. Evaluation
loaders ignore the extra checkpoint metadata and perform normal inference without exploration.

`routing_*` metrics log alpha (the effective utility weight), both supervision weights,
separate raw losses, mixture-weighted losses, and contributions after the overall 0.25
router multiplier, alongside score/utility means, selected-tile class
fractions and fixed/broken counts, candidate Spearman correlation, positive-utility capture,
and exploration counts per stratum. Warmup logs utility loss without its gradient or weight.
Correlations exclude constant-input images and log valid
image counts. Capture is the fraction of positive utility observed in selected plus sampled
exploratory candidates; it is neither complete-tile oracle coverage nor an unbiased estimate
of all-tile capture. Validation computes the same schedule's loss on selected tiles only,
so its candidate capture is trivially one when positive utility exists. Training metrics are
batch/image averages, not pooled complete-tile statistics. The recurrent frozen-base trainer
retains its separate objective and does not enable this joint-training exploration path.

Fine-tune the final tile refiner for recurrent high-resolution inference:

```bash
python train_recurrent.py
```

This freezes all other modules and keeps the core at 1024x1024. By default, the core refiner's
prediction and the additional 4096x4096 recurrent prediction each receive the base BCE, IoU,
and SSIM loss against the 4096x4096 target. These two full-image losses are summed before a single
optimizer update. Previous-pass predictions are detached, so gradients do not traverse recurrence.
Settings are module constants, following `train.py`; data paths, losses, CUDA setup, and run logging
are reused from base training.

The default resume path is `checkpoints_recurrent/best.pt`, falling back to `checkpoints/best.pt`
for initial fine-tuning. Set `RESUME_CHECKPOINT` to choose a different checkpoint. Base checkpoints
start a fresh refiner optimizer and epoch counter; recurrent checkpoints restore both. `EPOCHS`
is the total fine-tuning epoch limit, including resumed epochs. New full-model `best.pt` and
`latest.pt` files go into `checkpoints_recurrent/`. Set `CHECKPOINT_DIR` in `evaluate.py` to this
folder when running `evaluate_recurrent.py` with the fine-tuned model.

Defaults target the RTX 3060's 12 GB VRAM: one image per update, BF16, TF32, fused AdamW, 64 tiles
per refiner replay, and one prefetched batch per worker. Full-image loss gradients are computed
first, then selected refiner tiles are replayed for backpropagation. This avoids retaining all
refiner activations, at the cost of additional forward work. `COMPILE_REFINER` is opt-in because
compilation startup can outweigh its benefit for short runs. Full-resolution GPU memory use and
speed still need measurement on the training machine.

Train with DDP on every visible GPU (requires at least two):

```bash
python train_ddp.py
```

The DDP entry point defaults to compilation and AMP disabled. It may alternatively be launched with
`torchrun --standalone --nproc-per-node=2 train_ddp.py` when two GPUs are visible.

Both training scripts save logs under `LOG_DIR` (default `./logs/`), in a separate UTC timestamp
folder for each invocation, including resumed runs. `metrics.csv` contains one row per completed
epoch with the zero-based epoch, optimizer step, all mean training metrics, validation metrics,
and learning rates. DDP training means include all ranks; only rank zero writes logs.
`hyperparameters.json` records the model configuration, training settings, effective batch size,
and optimizer parameter-group settings after restoring any checkpoint. Checkpoints still use
`CHECKPOINT_DIR`. Metrics for an interrupted, incomplete epoch are not saved.

Run the ten-sample QAT experiment, export float and QDQ INT8 ONNX models, benchmark both on CPU and
GPU when available, and evaluate the quantized model on DIS-TE1:

```bash
python -m onnx_perf.quantize_qat
```

Runtime optimization and ONNX performance tools are in [onnx_perf](./onnx_perf/README.md).
The main ONNX exporter remains `export_onnx.py`. QAT outputs default to `onnx_perf/quantized/`.

Use `--skip-accuracy` to run fitting, export, and timing without segmentation metrics. CPU-only
machines can use `--qat-device cpu`; evaluation uses the CPU provider by default.

The model currently assumes square inputs whose side is divisible by 32 and by the output tile size.


Evaluation pairs are read from `./eval_images/` and `./eval_masks/` using the same identical-filename scheme as training pairs. Validation runs after every epoch and reports loss, IoU, and Dice.

Evaluate IS-Net using the DIS submodule's existing checkpoint:

```bash
python evaluate_isnet.py
```

Configure dataset selection, input resolution, compilation, AMP, and output binarization in
`evaluate_isnet.py`; these settings are independent of `evaluate.py`. Its default checkpoint
is `DIS/saved_models/IS-Net-DIS/isnet.pth`. It evaluates the configured DIS test fold or skin
slice. It imports ISNetDIS directly from the initialized submodule, pairs images and masks
by filename stem, and reads them on demand with this project's evaluation flow. It does not use IS-Net's
data loader or dataset caches.

Inputs follow IS-Net's 1024-pixel bilinear resize, uint8 quantization, and RGB normalization
by `image / 255 - 0.5`. The primary probability map is resized to the original dimensions
and min/max normalized as in the submodule's inference script. Constant maps return zeros.
Masks are continuous uint8 predictions when `BINARIZE_PREDICTION = False`; setting it
to `True` thresholds them at 0.5. The current sparse-model evaluator returns binary predictions, so
keep this output-policy difference in mind when comparing its scores with IS-Net's.
The evaluator uses this project's metric process pool to report IoU, thresholded IoU,
S/F/E measures, weighted F-measure, MAE, HCE, and elapsed/inference timing. It forwards its
own `IOU_AT` and `DO_HCE` settings to the pool.

With `BINARIZE_PREDICTION = True`, F-measure's threshold curve is almost flat: thresholds
1 through 255 select the same foreground, while threshold 0 selects the entire image.
For nonconstant binary predictions, the adaptive threshold also selects that foreground.
Adaptive and maximum F-measure therefore match when the foreground mask scores at least
as well as the all-foreground endpoint; their curve mean differs by only one of 256 samples.
Continuous predictions retain confidence rankings and allow the three measures to separate.
This matches the canonical BiRefNet metric code. Unlike the IS-Net evaluator's final
binarization, `evaluate.py` binarizes before Lanczos resizing, which can create gray edge
pixels and make its threshold curves vary even when its model output was thresholded.

Measure foreground/background color separation across all DIS splits:

```bash
python dis_color_distance.py --dataset-root /home/samuel/ai_data/DIS5K
```

This reports mean ΔE76 for DIS-TR, DIS-VD, DIS-TE1 through DIS-TE4, and their combined
evaluation set. Each native-resolution RGB pixel is converted from assumed sRGB to CIELAB
(D65 white, 2-degree observer). Foreground is mask >128. The statistic is the Euclidean
distance between mean foreground and background Lab colors, averaged equally over images.
It does not convert mean RGB colors to Lab, and it does not resize or sample images.
Masks lacking either region are excluded from averages and counted explicitly.

Outputs are `analysis/dis_color_distance/per_image.csv` and `summary.json`, including
individual mean colors, distances, pixel counts, split means, standard deviations, medians,
and missing-region counts. Use `--output-dir` for a different output location. Source files
are paired by filename stem; duplicate or unmatched image files and dimension mismatches
raise errors. Metadata files such as `.DS_Store` are ignored.

Defaults use four CPU workers and 256-row processing chunks. A temporary 192 MiB lookup
converts every possible 8-bit RGB color using the same Lab conversion and is shared between
workers, then deleted. `--direct-conversion` disables that acceleration. `--workers`,
`--chunk-rows`, and `--mask-threshold` control parallelism, temporary arrays, and segmentation.
These means describe global color contrast; they do not measure texture, local boundaries,
or model reliance on color, so they cannot alone explain augmentation effects.
