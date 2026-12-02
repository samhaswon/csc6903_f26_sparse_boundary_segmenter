# Canonical K=192 FP32 runtime comparison

All new runs use the canonical DIS checkpoint, batch one, 1024×1024, K=192,
FP32, and the existing NCHW model path and graph inputs. CUDA EP explicitly
disables preferred NHWC conversion. TensorRT may choose internal formats.
The seeded input and eager reference come from the existing preparation helper.

The naive ONNX graph keeps the original Swin forward and disables ONNXScript
optimization, following the historical canonical export. ORT basic folding and
Col2Im compatibility lowering are applied before CUDA inference. The optimized
graph uses the existing cached Swin specialization, bounded geometry folding,
ORT basic folding and Col2Im lowering. Both CUDA EP runs enable the normal ORT
runtime optimization passes. The earlier K=192 sweep compared the same categories
with a host-I/O timing convention.

| Historical K=192 export | CUDA EP median, ms | TensorRT EP median, ms |
|---|---:|---:|
| Original, with compatibility preprocessing | 642.539 | 337.918 |
| Cached Swin and geometry folding | 628.379 | 338.909 |
| SDPA and geometry folding | 628.201 | 337.702 |

This historical comparison puts the export-pass gain at about 2.2% for CUDA EP.
TensorRT EP was about 1.9× faster on the original graph and one TensorRT partition
executed the full model. [Project Log](../../PROJECT_LOG.md#eight-thread-cpu-and-swin-specific-export-optimization-audit)

The recreated prepared graphs contain 1,857 and 1,143 ONNX nodes, respectively.
Both contain 99 Conv, 52 Gemm and 31 MatMul nodes. Most of the reduction is in
transposes, shape operations, slicing and gathers. The optimized artifact grew
from about 121 MiB to 233 MiB as more data became constant initializers.

## Matched CUDA results

| K=192 FP32 runtime | CUDA event median, ms | Summed kernel time, ms | Kernel launches |
|---|---:|---:|---:|
| PyTorch eager | 753.829 | 750.614 | 977 |
| ORT CUDA EP, naive export | 636.347 | 633.330 | 1,042 |
| ORT CUDA EP, cached and folded export | 622.712 | 619.830 | 989 |
| Native TensorRT, cached and folded export | 335.243 | 329.071 | 447 |

All four matched the seeded PyTorch reference within `rtol=atol=1e-3`, with
zero thresholded pixel differences. Maximum absolute logit error was below
4.7e-5. The existing passes reduced CUDA EP median time by 2.1%, eliminated the
30 CPU-assigned nodes, and reduced CUDA-assigned nodes from 1,128 to 1,026.
TensorRT was 1.86× faster than CUDA EP on the same optimized ONNX file and
2.25× faster than eager PyTorch. The large gap appears in summed GPU kernel
time as well as whole-inference CUDA event time.
[Eager profile](eager/profile.json) · [Naive CUDA profile](cuda_naive_repeat/profile.json) ·
[Optimized CUDA profile](cuda_optimized/profile.json) · [TensorRT profile](tensorrt/profile.json)

The first naive run saved its validated result at 635.836 ms, then hit a CUDA
allocator error during shutdown. The repeat with explicit CUDA EP session
cleanup exited cleanly and reproduced the launch count. [First naive run](cuda_naive/profile.json)

## What the engine changes

The native K=192 engine emitted 519 engine layers and the trace recorded 447
CUDA kernel launches. Layer and launch counts describe different things. The
engine inspector shows ordinary NCHW FP32 convolution tactics, including a
dedicated direct 7×7 depthwise tactic, and Turing SGEMM tactics. The refiner's
`node_conv2d_87` fused with ReLU, and `node_conv2d_88` fused with the learned
channel scale and residual addition. Swin GEMMs absorb bias, and generated
kernels combine pointwise operations, reshaping, normalization reductions and
data movement where supported. The selected halo gather lives inside a generated
kernel that produces the final selected patch tensors. TensorRT chooses internal
formats and can reuse or avoid intermediate writes across these fused sequences.
[Engine inspector output](tensorrt/layers.json)

The optimized CUDA EP trace still has 53 standalone Add kernels (30.51 ms)
and 22 standalone ReLU kernels (23.06 ms). Eager PyTorch has 138 standalone
elementwise Add kernels in its dominant add variant (125.42 ms). The optimized
CUDA EP trace also spends 154.46 ms in 105 launches of its most-used SGEMM
variant, while TensorRT selects several different tile sizes and fused GEMM
epilogues. The traces support both fewer intermediate operations and different
implementations of the expensive operations. The measurements do not isolate
the speedup due to each fusion or tactic.

On this build, convolution layer times sum to 141.34 ms, including 79.06 ms for
refiner convolutions. GEMM totals 80.80 ms and generated kernels total 84.76 ms.
These are attribution estimates from a separate profile pass. The raw trace
captures actual CUDA launches. [TensorRT profile](tensorrt/profile.json)

## Reproduction

```bash
OMP_NUM_THREADS=4 .venv/bin/python -u -m onnx_perf.benchmark_precision \
    --stage prepare --k 192 --output-dir /tmp/sbs-trt-audit
OMP_NUM_THREADS=4 .venv/bin/python -u -m analysis.tensorrt_k192_comparison.compare \
    prepare-naive /tmp/sbs-trt-audit /tmp/sbs-trt-audit/models/k192/naive_fp32.onnx
.venv/bin/python -m pip install --no-deps --target /tmp/sbs-k192-ort onnxruntime-gpu==1.29.0
```

GPU commands require host GPU access. Run them sequentially to avoid contention.

```bash
root=/tmp/sbs-trt-audit
models="$root/models/k192"
out=analysis/tensorrt_k192_comparison
.venv/bin/python -u analysis/tensorrt_export_audit/profile_engine.py \
    "$models/fp32.onnx" "$root/image.npy" "$models/reference.npy" "$out/tensorrt" \
    --non-default-stream --capture-kernels
.venv/bin/python -u -m analysis.tensorrt_k192_comparison.compare eager "$root" "$out/eager"
PYTHONPATH=/tmp/sbs-k192-ort .venv/bin/python -u -m analysis.tensorrt_k192_comparison.compare \
    cuda "$root" "$out/cuda_naive" --model "$models/naive_fp32.onnx"
PYTHONPATH=/tmp/sbs-k192-ort .venv/bin/python -u -m analysis.tensorrt_k192_comparison.compare \
    cuda "$root" "$out/cuda_optimized" --model "$models/fp32.onnx"
```

Thirty CUDA event intervals follow five warmups for each case, with device-bound
I/O and an explicit non-default CUDA stream. These intervals measure elapsed
device timeline time, which can include idle time between launches. A separate
CUPTI trace measures summed CUDA kernel durations and launch counts for one
forward. Kernel durations can overlap and exclude unoccupied intervals. ORT
provider placement is collected separately and uses no CPU latency measurement.
Timing excludes initialization, profiling, and transfers of model input and
output. The native TensorRT builder uses optimization level 3 and a 512 MiB
workspace. The per-layer inspector output includes optimized graph fusions and
selected tactics. [NVIDIA TensorRT optimization guide](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html)
