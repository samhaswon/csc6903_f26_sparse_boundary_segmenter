# Portable FP32 folding at K=192

These experiments use the canonical DIS SwinV2 checkpoint, batch one, 1024×1024,
K=192, FP32 and the existing NCHW model path. The ONNX files use standard opset-21
operators. The experiment is opt-in and uses a fresh checkpoint instance for
each variant. The baseline is the prior cached Swin, geometry-folded and
Col2Im-lowered export.

## Rewrites

- `folds` moves the three decoder gate 1×1 affine projections before their 2×
  bilinear resize and keeps sigmoid after resize. It folds learned residual
  scales into pointwise weights and biases. It also trims dead halo pixels
  after the final spatial consumers. The late refiner blocks need 34×34 and
  32×32 output positions, respectively, for the 32×32 correction. Cropping
  stays after the tile attention and retains the spatial context each later
  dilated convolution can see.
- `projection` adds a split input projection. Detail stays at 40×40, coarse
  and semantic sources are projected at 10×10, and context is projected at
  1×1. The affine terms are summed and the bias is applied once.
- `projection-low` adds the projected context before the low-resolution
  bilinear resize to remove a full-resolution broadcast add.
- `valid` uses the `projection-low` folds and reduces padding on two late
  depthwise convolutions to produce their live output regions directly.
- `gather` adds direct selected-halo gather to `projection`. It preserves zero
  padding and tile order using selected tile origins and static patch offsets.
- `swin` is an independent SwinV2 patch-merger rewrite researched by the Luna
  subagent. A stride-2 2×2 convolution combines the learned four-phase
  reduction. The padding and post-reduction LayerNorm are preserved, and
  total MACs stay the same. The original path's internal Swin layout
  conventions are used at its boundaries.

Convolution, Gemm and MatMul counts use inferred static shapes. A
multiply-accumulate counts as two FLOPs. The count omits elementwise operations,
normalization, interpolation, address math and memory transfers. The baseline
agrees with the approximately 420 GFLOP model estimate. Trimming refiner
pointwise work alone removes 14.44 GFLOPs and about 215 MiB of logical
output elements across four pointwise tensors. These are graph-level volumes.
Actual memory traffic depends on the execution provider.

At an assumed 3 TFLOP/s FP32 peak, 335 ms provides a peak budget of roughly
1,005 GFLOPs. Dividing 420 GFLOPs by the measured 335 ms gives roughly
1.25 TFLOP/s of effective throughput for the counted operations. The elapsed
time cannot reveal the actual number of GPU arithmetic instructions or how
much of the runtime was bandwidth-limited. The TensorRT reference uses the
prior K=192 build on the baseline graph. [K=192 runtime comparison](../tensorrt_k192_comparison/README.md)

## Results

| Export | Conv/Gemm/MatMul GFLOPs | CUDA EP median, ms | Latency reduction |
|---|---:|---:|---:|
| Baseline | 420.117 | 621.157 | |
| Affine folds and halo trimming | 403.891 | 606.002 | 2.44% |
| Split projection | 399.295 | 607.212 | 2.24% |
| Split projection, low-resolution context add | 399.295 | 607.084 | 2.27% |
| Split projection, low-resolution context add and valid depthwise | 399.104 | 600.521 | 3.32% |
| Split projection and selected gather | 399.295 | 598.183 | 3.70% |
| Swin stride-2 patch merging alone | 420.117 | 620.908 | 0.04% |
| TensorRT baseline reference | 420.117 | 335.243 | |

On the seeded input, all seven CUDA EP cases matched the reference binary mask
exactly, with maximum absolute logit error under 5.1e-5. ORT assigned the entire
graph to CUDA for every case. An independent trace showed 617.84 ms of summed
kernel time for the baseline and 597.32 ms for the fastest variant, even as
launches rose from 989 to 1,005. The selected gather avoids generating the
150 MiB logical all-tile detail column tensor before selecting 28.125 MiB of
patch values at K=192. This does not count index buffers or indicate physical
DRAM traffic. The Swin rewrite reduced observed launches to 974 and produced
no material latency gain.

All six exports also matched the baseline binary masks on three DIS-TE1 images
in untimed CPU EP runs. Maximum absolute logit error was 1.02e-4 across the
18 comparisons. [Real-image equivalence results](real_validation.json)

The fastest variant removed 20.82 GFLOPs and saved 22.97 ms, closing about 8%
of the original CUDA EP to TensorRT latency gap. TensorRT's baseline remained
about 1.78× faster. Splitting the input projection alone added memory operations
and failed to improve on the simpler folds despite reducing Conv arithmetic.
The variant with valid depthwise convolutions had the lowest
arithmetic count. The two fastest variants are within 2.34 ms on this run, so
their relative ordering warrants a repeat before picking a default.

## Reproduction

Use the baseline artifacts and isolated ORT GPU installation from the
[K=192 runtime comparison](../tensorrt_k192_comparison/README.md). With the
project's regular CPU ORT environment, export each variant:

```bash
for variant in folds projection gather swin projection-low valid; do
    OMP_NUM_THREADS=4 .venv/bin/python -u -m analysis.onnx_fp32_folding.export_variants \
        "$variant" /tmp/sbs-trt-audit "/tmp/sbs-fp32-folds/$variant"
done
.venv/bin/python -m analysis.onnx_fp32_folding.count_macs \
    /tmp/sbs-trt-audit/models/k192/fp32.onnx /tmp/sbs-fp32-folds/*/fp32.onnx
```

Each export first compares eager logits and the selected tile set with the
unmodified checkpoint on the seeded input. For timing, use GPU access and run
the cases sequentially. Set `model` to the prepared baseline or variant ONNX
path and `variant` to the output subfolder.

```bash
PYTHONPATH=/tmp/sbs-k192-ort OMP_NUM_THREADS=4 .venv/bin/python -u \
    -m analysis.tensorrt_k192_comparison.compare cuda /tmp/sbs-trt-audit \
    "analysis/onnx_fp32_folding/$variant" --model "$model" --timing-only
```

The timer uses 30 CUDA event intervals, five warmups, device I/O and a
non-default stream. ORT hit a CUDA host-allocator error during session cleanup
with and without CUPTI. The runner writes verified samples before closing the
session. Raw traces from the initial capture loop and timing reports from
subsequent runs are retained locally under the case directories.

Check ONNX equivalence on three DIS-TE1 images without timing CPU inference.

```bash
OMP_NUM_THREADS=4 .venv/bin/python -u -m analysis.onnx_fp32_folding.validate_real \
    "$DIS_ROOT/DIS-TE1" analysis/onnx_fp32_folding/real_validation.json \
    /tmp/sbs-trt-audit/models/k192/fp32.onnx /tmp/sbs-fp32-folds/*/fp32.onnx
```
