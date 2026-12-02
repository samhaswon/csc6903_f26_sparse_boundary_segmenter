# SwinV2 FP32 factorization latency at K=192

This benchmark uses the same canonical DIS checkpoint as the preceding
accuracy screen, `checkpoints/baseline_dis/best.pt` (SHA256
`a4d24cec83180b554888ba9ea45f7c9dfaaf8dc83a3c9e3290e965098769aade`).
The root-level `checkpoints/best.pt` has a different hash.

All six backend/graph pairs use batch one, 1024×1024 inputs, K=192, FP32,
the existing NCHW path and identical seeded input. The denominator for each
backend is the dense MLP graph with cached Swin, affine and halo folds, split
projection and selected patch gather. The two factored variants substitute
balanced truncated-SVD factors at 62.5% rank in either the last two stages or
all four stages. Two sequential dense FP32 projections implement each factor
pair. The benchmark applies the same ONNX preparation passes to both.

Latency uses 30 CUDA event intervals after five warmups, with device-resident
input/output and a non-default stream. No CPU latency is collected. TensorRT
uses native 10.16.1.11 with its level-3 builder, a 512 MiB workspace, TF32
disabled and a shared timing cache. CUDA EP uses isolated ORT 1.29.0. Every
backend validates against the corresponding graph's eager logits. The
factorized graph's own reference is necessary because its accuracy differs
from the dense checkpoint. Accuracy results predate training or fine-tuning.
[Accuracy screen](../swinv2_latent_factorization/README.md)

Static counts from the prepared ONNX graphs are 399.29, 382.38, and 373.93
GFLOPs for dense, late-stage, and all-stage, respectively. The three graphs
contain the same 101 convolution and 52 Gemm nodes. MatMul increases from
31 to 47 or 55 because each factorized projection adds one multiplication.
These counts describe graph operations, which the backends can fuse or lower.

## Results

| SwinV2 MLPs | CUDA EP median | Change | TensorRT median | Change |
|---|---:|---:|---:|---:|
| Dense folded baseline | 598.45 ms | | 327.99 ms | |
| Last two stages, 62.5% rank | 589.23 ms | −1.54% | 323.83 ms | −1.27% |
| All four stages, 62.5% rank | 584.72 ms | −2.29% | 321.76 ms | −1.90% |

All six runs matched their respective eager reference masks with zero differing
pixels and maximum absolute logit error below 2.1e-4. CUDA EP executed every
node and raised its host allocator error during teardown after saving validated
samples. The native TensorRT cases exited normally.

TensorRT GEMM layer time fell from 79.97 ms to 74.97 ms for late-stage and
73.13 ms for all-stage. Convolution layer time was essentially flat at roughly
132 ms. All-stage factorization saved 4.51 ms more than late-stage on CUDA EP
and 2.07 ms more on TensorRT. Accuracy recovery through training remains the
main condition for adopting either variant.

## Reproduction

Prepare the dense selected-gather graph and seeded reference using the
[portable folds instructions](../onnx_fp32_folding/README.md). Export the factors:

```bash
for case in late_mlp_625 mlp_625; do
    OMP_NUM_THREADS=4 .venv/bin/python -u -m analysis.swinv2_factorized_latency.export \
        "$case" /tmp/sbs-trt-audit/image.npy "/tmp/sbs-factorized/$case"
done
```

Run these commands outside the sandbox, sequentially for each graph.
Set `assets` to its artifact root, `model` to its prepared ONNX file,
and `case_dir` to its result directory. For the dense baseline, `assets`
is `/tmp/sbs-trt-audit` and `model` is `/tmp/sbs-fp32-folds/gather/fp32.onnx`.
For each factor case, `assets` is `/tmp/sbs-factorized/$case` and
`model` is `$assets/fp32.onnx`.

```bash
.venv/bin/python -u analysis/tensorrt_export_audit/profile_engine.py \
    "$model" "$assets/image.npy" "$assets/models/k192/reference.npy" \
    "$case_dir/tensorrt" --non-default-stream --timing-cache /tmp/sbs-factorized/sm75.timing
PYTHONPATH=/tmp/sbs-k192-ort .venv/bin/python -u -m analysis.tensorrt_k192_comparison.compare \
    cuda "$assets" "$case_dir/cuda" --model "$model" --timing-only
```
