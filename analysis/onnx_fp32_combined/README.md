# Combined FP32 CUDA EP benchmark

The four cases use `checkpoints/baseline_dis/best.pt`, 1024×1024 input, batch
one, K=192, FP32 and NCHW on the GTX 1650 Ti. The baseline uses the original
Swin forward with ORT basic compatibility preprocessing and nonoverlapping
Col2Im lowering. All cases run under CUDA EP 1.29.0 with its usual graph
optimizations and TF32 disabled.

- `naive` is the original dense export with compatibility preparation.
- `gather` is the previous fastest weight-preserving export. It includes
  cached Swin constants, static geometry folding, decoder gate projection
  before resize, folded residual scales, late refiner halo trimming, split
  refiner input projections and selected-patch gathering.
- `gather-valid` also adds projected context before the low-resolution
  resize and reduces padding on the two late depthwise convolutions so they
  compute only the live output region.
- `combined` additionally replaces the two detail-stem GroupNorms with
  reshaped InstanceNormalization and the original per-channel affine terms.

The comparison focuses on preserving the checkpoint's function. It uses
dense Swin MLPs, the original NCHW pointwise convolutions and CUDA EP's default
NCHW preference. Each timing uses 30 CUDA event intervals, five warmups and
GPU-resident I/O. The seeded eager output checks each case before timing.

## Results

| Export | Median CUDA time | Reduction vs. baseline | Conv/Gemm/MatMul GFLOPs |
|---|---:|---:|---:|
| Original baseline | 633.77 ms | | 420.12 |
| Previous fastest, with selected gather | 596.42 ms | 5.89% | 399.29 |
| Selected gather plus live-region depthwise and low-resolution context | 590.81 ms | 6.78% | 399.10 |
| Full stack with InstanceNormalization | 584.38 ms | 7.79% | 399.10 |

The full stack saved 49.39 ms versus the original export and 12.04 ms versus
the previous fastest export in this sweep. InstanceNormalization accounted for
6.43 ms of the measured improvement over the weight-preserving folds on this
graph. The full graph assigned all 1,027 runtime nodes to CUDA EP, compared
with 1,128 CUDA and 30 CPU assignments for the original export. All four
cases matched the seeded eager binary mask exactly. Maximum absolute logit
error across the four was 4.67e-5.

The last two variants matched the original CUDA EP masks on all three untimed
DIS-TE1 images. Maximum logit error was 1.04e-4. ORT's recurring allocator
error appeared during teardown after the timed samples were saved.
[Real-image results](combined/real_validation.json)

The final graph uses standard operators and is available locally as
[`combined/fp32.onnx`](combined/fp32.onnx). Cached static data makes the
serialized artifact about 233 MiB, compared with 121 MiB for the original.
Peak VRAM was outside this benchmark. The InstanceNormalization rewrite
remains backend-sensitive. Its earlier CPU EP test recorded a one-pixel mask
difference. [Independent operator trials](../onnx_nchw_operator_trials/README.md)

## Reproduction

Use the canonical checkpoint and isolated GPU ORT setup from the
[K=192 comparison](../tensorrt_k192_comparison/README.md).
The assets directory holds the prior seeded image and eager reference.
If regenerating it, use the baseline ONNX precision preparation helper at
K=192 with seed 42, or evaluate the checkpoint on the same NumPy FP32 image.

```bash
root=/tmp/sbs-combined-fp32
OMP_NUM_THREADS=4 .venv/bin/python -u -m analysis.tensorrt_k192_comparison.compare \
    prepare-naive "$root/assets" "$root/naive/fp32.onnx"
for case in gather gather-valid; do
    OMP_NUM_THREADS=4 .venv/bin/python -u -m analysis.onnx_fp32_folding.export_variants \
        "$case" "$root/assets" "$root/$case"
done
.venv/bin/python -m analysis.onnx_nchw_operator_trials.rewrite \
    instance "$root/gather-valid" "$root/combined"
```

Run each GPU case separately or sequentially outside the sandbox. Keep the
case directories separate.

```bash
case=combined
PYTHONPATH=/tmp/sbs-k192-ort OMP_NUM_THREADS=4 .venv/bin/python -u \
    -m analysis.tensorrt_k192_comparison.compare cuda "$root/assets" \
    "analysis/onnx_fp32_combined/$case" --model "$root/$case/fp32.onnx" --timing-only
```
