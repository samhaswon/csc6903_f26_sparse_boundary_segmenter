# NHWC comparison on the original dense K=192 export

This experiment uses the canonical DIS checkpoint at batch one, 1024×1024,
K=192 and FP32 on the GTX 1650 Ti. Both backends read the same original dense
ONNX graph, with the common ORT basic preprocessing and nonoverlapping Col2Im
lowering for backend compatibility. It uses the original Swin forward and
omits the experimental graph folds and factors. The graph SHA256 is
`3a241ff989da3622228d7c88b6c7999eae0d31b9579c45695b8309be60311264`.

CUDA EP 1.29.0 toggles `prefer_nhwc` while keeping the original NCHW input
and output bindings. This enables internal NHWC layout rewriting where
supported. Native TensorRT 10.16.1.11 compares linear and HWC bindings on
the same graph, with the builder free to select layouts internally in both
cases. The harness verifies the actual engine binding formats and strides.
Prepacking the input outside the CUDA event intervals represents a caller
that already supplies channel-last GPU input. [CUDA EP layout option](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#prefer_nhwc)
[TensorRT I/O formats](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/io-formats-sparsity.html)

Timing uses 30 CUDA event intervals, five warmups, GPU-resident input and
output, FP32 with TF32 disabled, and a non-default stream. Native TensorRT
uses the same level-3 builder, 512 MiB workspace and shared timing cache.
A seeded eager reference checks both layout modes.

## Results

| Backend | NCHW default | NHWC mode | Latency change |
|---|---:|---:|---:|
| CUDA EP | 635.07 ms | 808.31 ms | +27.28% |
| Native TensorRT | 334.03 ms | 334.46 ms | +0.13% |

CUDA EP rewrote 99 Conv and three AveragePool nodes to its internal NHWC
domain. The NHWC runtime graph contains 30 device-to-host and 30 host-to-device
copy nodes. The default graph contains none of those explicit copy nodes and
reports 30 CPU-assigned nodes. The timings capture the combined layout and
partitioning changes. They do not isolate the cost of the copies.

TensorRT confirmed HWC binding formats and strides. The two engines had
overlapping sample ranges, 332.17–334.74 ms for linear and 332.21–336.69 ms
for HWC. They selected the same recorded tactics for corresponding compute
layers. The input reformat tactic changed and the HWC engine gained an output
reformat marked as a no-op for the single-channel logits.

All four runs matched the seeded reference mask exactly and had maximum
absolute logit error of 3.05e-5. The CUDA EP NHWC process hit the recurring
allocator error during teardown after saving the validated samples.

## Reproduction

Use the original ONNX artifacts and isolated ORT GPU install described in
the [canonical K=192 comparison](../tensorrt_k192_comparison/README.md).
Run one backend and layout at a time outside the sandbox.

```bash
root=/tmp/sbs-trt-audit
model="$root/models/k192/naive_fp32.onnx"
out=analysis/onnx_nhwc_baseline
PYTHONPATH=/tmp/sbs-k192-ort OMP_NUM_THREADS=4 .venv/bin/python -u \
    -m analysis.tensorrt_k192_comparison.compare cuda "$root" "$out/cuda_nhwc" \
    --model "$model" --timing-only --save-optimized --prefer-nhwc
.venv/bin/python -u analysis/tensorrt_export_audit/profile_engine.py \
    "$model" "$root/image.npy" "$root/models/k192/reference.npy" "$out/tensorrt_nhwc" \
    --non-default-stream --timing-cache /tmp/sbs-nhwc-sm75.timing --nhwc-io
```

Omit `--prefer-nhwc` or `--nhwc-io` and change the output directory for the
corresponding NCHW case. The audit used a copy of the prior FP32 tactic cache.
