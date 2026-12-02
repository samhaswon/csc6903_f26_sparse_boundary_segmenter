# FP32 TensorRT export audit

This first pass used K=128. The canonical deployment budget and NCHW comparison
are covered in the [K=192 follow-up](../tensorrt_k192_comparison/README.md).

The reference is the canonical SwinV2 DIS checkpoint at
`checkpoints/baseline_dis/best.pt`, batch one, 1024×1024, K=128. This is the
checkpoint used for the earlier FP32 provider and Swin ablation comparisons.

`runtime_optimization.py` already freezes relative-position bias, QKV bias,
attention scale and shifted masks, and tries SDPA, indexed window addressing,
channels-last execution and CUDA Graph capture. `runtime_onnx.py` already folds
static geometry and lowers nonoverlapping Col2Im. The earlier K=192 FP32 ablation
using those export passes measured TensorRT EP medians of 338.909 ms for cached
cosine attention and 337.702 ms for SDPA, versus 337.918 ms for the original.
Those historical medians include host I/O. The current audit starts from the
prepared, cached FP32 graph. [Project Log](../../PROJECT_LOG.md#eight-thread-cpu-and-swin-specific-export-optimization-audit)

TensorRT selects kernels and internal tensor formats for the target GPU and fuses
operator sequences across the graph. NVIDIA documents convolution with scale or
activation, pointwise fusion, and timing-based tactic selection. The engine
inspector records selected layer types, formats and tactics. The detailed
performance opportunity comes from the layers that still run after those
optimizations. [TensorRT 10.x optimization guide](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html)

## Engine results

TensorRT 10.16.1.11 on the GTX 1650 Ti ran the full FP32 graph in **293.45 ms
median GPU time** over 30 runs. Compared with eager PyTorch on the seeded audit
input, maximum absolute logit error was 3.05e-5 and all thresholded pixels
matched. The ONNX parser produced 4,447 network layers and the builder emitted
515 engine layers. Parser and engine counts refer to different representations.
The layer metadata shows convolution fused with ReLU, convolution fused with
residual scale and addition, GEMM with bias, and generated kernels that combine
pointwise operations with data movement. TensorRT skipped several candidate
tactics that exceeded available VRAM. [CUDA samples and layer timings](profile.json)
[Engine inspector output](layers.json)

- Convolution and GEMM layer times summed to 115.55 ms and 79.95 ms. The tile
  refiner convolutions alone accounted for 53.50 ms, including fused epilogues.
  Several individual refiner pointwise convolutions cost about 3–3.7 ms each.
- Generated kernels accounted for 71.03 ms. Several refiner residual kernels
  combine pointwise operations with an NCHW-to-NHWC transpose and cost about
  2 ms apiece. Explicit Reformat layers accounted for just 1.61 ms, so counting
  Reformat alone misses layout work embedded in generated kernels.
- The three dense decoder gate convolutions totaled 1.01 ms. The first refiner
  projection took 1.78 ms, and its input concatenation copies and two input
  resizes totaled 1.66 ms. The gather was inside a 0.95 ms generated kernel
  that also produced the detail, coarse and semantic patch tensors. The large
  logical all-tile Unfold outputs were absent from engine layer boundaries.
  The correction Scatter lowered to a copy and scatter totaling about 0.10 ms.

Use layer sums for attribution. Fused layers include all operations named in
their metadata, and execution on multiple streams can overlap.

## Candidate changes

- Start with a tile-refiner block. Keep the live residual and LayerNorm in
  NHWC and express the 96→192 and 192→96 pointwise projections as flattened
  pixel GEMMs with constant weights and bias. Convert layouts at the boundaries
  of the depthwise operation where needed. Compare this against the existing
  Conv+ReLU and Conv+residual fusions and extend to the dense decoder only if the
  block wins. This changes the exported activation layout and operator pattern.
  A PyTorch channels-last trial already exists. Extra copies or the loss of a
  fused epilogue can erase the benefit.
- Move each decoder fusion gate's affine 1×1 projection before its 2× bilinear
  resize. Keep the sigmoid after interpolation and keep the existing resize of
  the unprojected feature for the fusion input. The affine projection commutes
  with the model's edge-clamped bilinear interpolation. The three 112→112 gates
  would do about 0.809 billion fewer MACs per image, at the cost of interpolating
  a second 112-channel tensor per stage. An untimed FP32 check of the finest
  stage with its checkpoint weights gave maximum absolute error of 2.86e-6
  before sigmoid. Check routing stability because the gates can affect TopK
  indirectly.
- Gather only the chosen halo patches. Replace Pad → all-tile Unfold → Gather
  with a padded feature map and indices computed from the selected tile origins
  plus a constant kernel-offset grid. The native-detail all-tile tensor has
  39,321,600 floats (150 MiB) before selection. The selected tensor has 4,915,200
  floats (18.75 MiB) at K=128. These are logical graph volumes. Check the engine
  for actual materialization, and test a pixel-major GatherND with channel slices
  against GatherElements to avoid physically expanding indices across channels.
  A two-image untimed comparison of the flattened gather with the original
  unfold matched exactly. Keep zero padding and row-major tile order.
- Split the tile refiner's first 105→96 projection by source. Project the 24
  detail channels at 40×40, project the combined 49 coarse and semantic channels
  at 10×10 before bilinear upsampling, and project the 32 context channels at
  1×1 before broadcasting. Sum the terms and include the learned bias once.
  This saves about 1.53 billion MACs at K=128 and eliminates the 82 MiB concatenated
  input in the ONNX graph. The wider post-projection resize, extra launches and
  temporary sums may offset the arithmetic savings. An untimed FP32 check with
  checkpoint weights gave maximum absolute error of 1.91e-6.
- Improve correction writes and fold small affine epilogues. Crop the tile halo
  before the final pointwise prediction and test tile-major ScatterND with one
  index per selected tile, scattering complete tile slices. The current export
  expands indices per correction pixel and scatters into a zero canvas before
  adding the coarse prediction. Scattering updated tile slices into a tile-major
  base canvas can remove the zero canvas and full-image add if the base layout
  conversions are cheap. Separately, fold each refiner `pw2` channel scale into
  its weights and bias for runtimes that leave the Mul separate, and pack sibling
  delta/gate heads into a two-output 1×1 convolution followed by Split. These
  smaller changes are low priority when the engine already fuses the epilogue
  or when the surrounding reformats dominate.
- Preserve native GroupNormalization on a TensorRT-targeted FP32 export. ORT
  basic preprocessing expands the two normalization ops in the expanded detail
  stem. Keep the opset-21 operators through ONNX preparation, apply the existing
  Col2Im lowering independently, and check whether the parser generates a better
  normalization and layout sequence. The 10.16 parser lists GroupNormalization
  support. Compare the engine because operator support alone says little about
  kernel choice. [TensorRT 10.16 ONNX operator support](https://github.com/onnx/onnx-tensorrt/blob/release/10.16-GA/docs/operators.md)

The changes above retain the checkpoint and architecture. Algebraic equivalence
allows FP32 rounding differences. An untimed full-model eager check combined the
gate rewrite and the selected halo gather on the audit input. Selected tile IDs
and the binary mask matched exactly, and maximum absolute logit error was
1.91e-5. The split refiner projection was checked in isolation. Validate selected
tile IDs, logits and thresholded masks on identical inputs for each exported
variant, then repeat on real DIS images and at other tile budgets. Keep
normalization epsilon and interpolation semantics fixed. Tactic choice,
engine/timing caches, and CUDA Graph replay are runtime or builder controls.
The existing runtime runners already expose several of them.

## Reproduction

Prepare the canonical artifacts with the existing export helper. It also creates a
separate half-precision artifact as part of preparation. The audit loads only
`fp32.onnx`.

```bash
OMP_NUM_THREADS=4 .venv/bin/python -u -m onnx_perf.benchmark_precision \
    --stage prepare --k 128 --output-dir /tmp/sbs-trt-audit
.venv/bin/python -u analysis/tensorrt_export_audit/profile_engine.py \
    /tmp/sbs-trt-audit/models/k128/fp32.onnx /tmp/sbs-trt-audit/image.npy \
    /tmp/sbs-trt-audit/models/k128/reference.npy analysis/tensorrt_export_audit
```

The GPU command requires execution outside the sandbox on this machine. The
profile uses native TensorRT with a 512 MiB workspace, TF32 disabled, builder
optimization level 3, and device-resident bindings. Thirty CUDA event intervals
follow five warm-up forwards. Timing excludes data transfers and engine build.
TensorRT layer samples are collected in a separate pass. This run used the default
CUDA stream, for which TensorRT warned about possible extra synchronization.
Use the same stream configuration in any direct comparison.
