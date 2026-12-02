# K=192 CUDA EP kernel attribution

Profiled the fastest FP32 NCHW portable export, which adds selected patch
gathering to the halo, affine and split-projection folds. The prior timing
run measured 598.18 ms median with device-resident input and output. A new
warmed capture attributed all 1,005 launches and 594.62 ms of summed device
kernel time to ORT nodes. Explicit CUDA copies and memsets added 0.94 ms.
All executed nodes used CUDA EP.

| Operator family | Summed GPU time | Share of kernel time |
|---|---:|---:|
| Convolution | 241.81 ms | 40.7% |
| Gemm, MatMul and FusedMatMul | 129.73 ms | 21.8% |
| Pointwise arithmetic and activations | 95.25 ms | 16.0% |
| LayerNorm, ReduceL2 and ReduceMean | 55.05 ms | 9.3% |
| Transpose | 33.40 ms | 5.6% |
| Other, including slice, split, resize and softmax | 39.39 ms | 6.6% |

Pointwise includes Add, Relu, Mul, Gelu, QuickGelu, Div, Sub and Sigmoid.
Some GroupNorm arithmetic uses separate pointwise and reduction operators.
Convolution includes the device kernels launched by each Conv node, which may
include internal epilogues and data preparation. Total Conv time broke down
into 140.24 ms pointwise, 55.27 ms depthwise 7×7, 35.49 ms depthwise 3×3,
7.76 ms depthwise 5×5, and 3.04 ms for other convolutions.

| Model region | Summed GPU time |
|---|---:|
| Tile refiner and tile-shaped work | 198.37 ms |
| SwinV2 encoder | 190.04 ms |
| Dense decoder | 133.87 ms |
| Native detail stem | 63.00 ms |
| Unclassified | 8.81 ms |
| Other directly labeled patch I/O | 0.53 ms |

- The refiner's twelve residual pointwise convolutions cost 78.45 ms.
  The four largest expansion nodes take about 7.6–8.0 ms each. The refiner
  also has 23.49 ms of LayerNorm, 17.75 ms of Transpose and 16.21 ms of
  standalone ReLU. These results localize the main refiner opportunity to the
  pointwise path and its surrounding activations and data movement.
- SwinV2 GEMMs account for 112.86 ms, compared with 13.40 ms for cosine
  Q/K norm reductions. BiasSoftmax and Softmax combine for under 5 ms over
  the whole graph. Optimizing softmax alone has a low latency ceiling.
- The P256 decoder stage accounts for 84.17 ms, with 46.66 ms specifically
  spent in its 7×7 depthwise convolutions.
- The native detail stem includes 19.61 ms from shape-identified operations
  in the inlined GroupNorm sequences. This attribution uses tensor shapes.
- GatherElements, TopK and ScatterElements together account for about 0.81 ms
  of direct kernel time. The figure excludes padding, index arithmetic,
  patch projections and all other producers or consumers.

## Method and reproduction

The ORT wheel emits node windows but lacks its built-in CUDA profiling.
Captured ORT and CUPTI together and used the CUDA correlation ID to locate
each device kernel's host launch. Aligned the CPU timestamps via the trace
base time and ORT profiling start time, then associated launches with the
enclosing ORT node window. The resulting durations are exclusively CUDA kernel
durations. ORT host durations are used for attribution. Launch attribution
was unchanged when the timestamp search was offset by up to 2 microseconds.
[ORT GPU profiling documentation](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html#gpu-profiling)

Stage labels use exporter metadata and matching optimized tensor names.
Operations without source scopes are labeled by shape only for distinctive
refiner and detail stem tensors. The remaining 8.81 ms is unclassified by
stage. One instrumented forward provides a breakdown and the separate 30-run
benchmark provides the latency median.

```bash
PYTHONPATH=/tmp/sbs-k192-ort OMP_NUM_THREADS=4 .venv/bin/python -u \
    -m analysis.cuda_ep_kernel_profile.capture /tmp/sbs-fp32-folds/gather/fp32.onnx \
    /tmp/sbs-trt-audit/image.npy analysis/cuda_ep_kernel_profile/capture
.venv/bin/python -m analysis.cuda_ep_kernel_profile.summarize \
    analysis/cuda_ep_kernel_profile/capture /tmp/sbs-fp32-folds/gather/raw.onnx
```

The capture requires GPU access outside the sandbox. Raw CUDA events, the
ORT node profile and per-kernel attribution are in [capture](capture/).
