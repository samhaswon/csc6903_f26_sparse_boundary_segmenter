# NCHW pointwise MatMul and GroupNorm trials

Both trials start from the dense, FP32, canonical DIS K=192 graph with the
existing export folds and selected gather. Neither trial changes learned
weights, batch size, resolution, routing budget, or NCHW I/O.

- **Pointwise MatMul** rewrites only the first tile refiner block's two 1×1
  convolutions. It flattens spatial dimensions from NCHW to N,C,HW and
  left-multiplies by the 2D convolution weight. It broadcasts the original
  bias and reshapes to NCHW. The replacement preserves arithmetic and
  introduces no transpose.
- **InstanceNormalization** rewrites the two native detail stem GroupNorm
  operators before basic ORT preprocessing inlines them. It reshapes each
  group to a channel of an N,G,L tensor. InstanceNormalization computes
  the same per-group FP32 statistics using the original epsilon. A reshape
  and the existing channel scale and bias restore the learned affine.
  Both cases use standard ONNX operators.

All graph pairs use the same seeded input and eager PyTorch reference. Each
timing is the median of 30 CUDA event intervals after five warmups, using
device-resident I/O and a non-default CUDA stream on the GTX 1650 Ti.
CUDA EP uses ORT 1.29.0 and the default NCHW preference. Native TensorRT
10.16.1.11 uses a 512 MiB workspace and level-3 builder with an FP32 tactic
cache. FP32 TF32 execution is disabled for both.

The three graphs each count 399.29 GFLOPs in Conv, Gemm and MatMul combined.
The optimized CUDA EP graph keeps two InstanceNormalization nodes and drops
all four explicit ReduceMean nodes, reducing the total from 1,049 to 1,031.
The MatMul trial retains two added MatMul and two bias Add nodes and grows
the graph to 1,055 nodes. All three have 149 Transpose nodes.

## Results

| Graph | CUDA EP median | Change | TensorRT median | Change |
|---|---:|---:|---:|---:|
| Matched baseline | 596.21 ms | | 328.32 ms | |
| First-block NCHW MatMul | 600.29 ms | +0.68% | 331.63 ms | +1.01% |
| Detail stem InstanceNormalization | 591.11 ms | −0.86% | 327.85 ms | −0.14% |

TensorRT's baseline fuses the first pointwise convolution with ReLU. The
MatMul graph instead has separate GEMM and generated epilogue kernels. The
two GEMMs took 9.91 ms and their generated epilogues took 6.10 ms in the
instrumented pass. The latter includes bias, activation, or residual and
layout operations. The one-block rewrite showed no latency benefit.

InstanceNormalization saved 5.10 ms in the CUDA EP run. The small TensorRT
difference is within the overlapping sample ranges. CUDA EP executed every
node in all three graphs and hit the recurring allocator error after saving
validated samples. All six cases matched the seeded eager mask exactly.

Three untimed DIS-TE1 images also matched the CUDA EP baseline masks exactly
for InstanceNormalization, with maximum absolute logit error of 3.34e-6.
On CPU EP the MatMul graph matched baseline logits exactly on all three.
InstanceNormalization's largest CPU logit difference was 1.62e-3 and one
pixel crossed the threshold on that image, exceeding the check's tolerance.
[CPU results](real_validation.json) · [CUDA results](cuda_real_instance.json)

## Reproduction

Prepare the selected-gather baseline described in the
[portable folds audit](../onnx_fp32_folding/README.md), then generate the
independent variants.

```bash
for case in matmul instance; do
    .venv/bin/python -m analysis.onnx_nchw_operator_trials.rewrite "$case" \
        /tmp/sbs-fp32-folds/gather "/tmp/sbs-operator-trials/$case"
done
```

Run sequentially outside the sandbox. Set `model` to the selected graph and
`case_dir` to its report directory. The baseline is
`/tmp/sbs-fp32-folds/gather/fp32.onnx`.

```bash
root=/tmp/sbs-trt-audit
PYTHONPATH=/tmp/sbs-k192-ort OMP_NUM_THREADS=4 .venv/bin/python -u \
    -m analysis.tensorrt_k192_comparison.compare cuda "$root" "$case_dir/cuda" \
    --model "$model" --timing-only --save-optimized
.venv/bin/python -u analysis/tensorrt_export_audit/profile_engine.py \
    "$model" "$root/image.npy" "$root/models/k192/reference.npy" "$case_dir/tensorrt" \
    --non-default-stream --timing-cache /tmp/sbs-operator-trials/sm75.timing
```
