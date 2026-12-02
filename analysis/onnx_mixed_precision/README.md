# FP16 SwinV2 and statically quantized INT8 decoder

The source is the optimized canonical DIS export, with 1024×1024 NCHW input,
batch one and K=192. The mixed graph stores and computes the extracted
SwinV2 encoder in FP16 with FP32 I/O and FP32 casts at its four output
boundaries. Decoder Conv and Gemm are signed QDQ targets, using per-channel
weights and per-tensor activations. The ranges come from symmetric MinMax
calibration on 24 seeded DIS-TR images using the optimized FP32 graph.
Decoder normalization, nonlinearities and dynamic attention products, as
well as the detail stem, router selection and refiner, retain FP32. The 69
targets include 67 Conv and two Gemm nodes. Graph precision and kernel
precision are reported separately.

CUDA EP results use ORT 1.29.0 with the default NCHW preference and TF32
disabled. They use 30 CUDA event intervals after five warmups on the same
held-out image, with device-resident I/O and a non-default stream. An
independent NVML observer samples process VRAM at 15 ms intervals during
session setup and warm-up, then pauses during timing. These are sampled
peaks, so brief allocation spikes can be missed. Runtime placement and
one CUDA kernel trace are captured separately from timing. Twelve
seeded DIS-TE1 images provide a small accuracy check.

## Results

| Export | ONNX file | Session peak VRAM | Inference peak VRAM | Median CUDA time | Mean IoU |
|---|---:|---:|---:|---:|---:|
| Optimized FP32 | 232.85 MiB | 634 MiB | 2,170 MiB | 583.44 ms | 0.6766 |
| FP16 encoder, FP32 decoder control | 122.92 MiB | 256 MiB | 3,522 MiB | 933.96 ms | 0.6767 |
| FP16 encoder, INT8 QDQ decoder | 117.62 MiB | 252 MiB | 2,174 MiB | 985.80 ms | 0.4563 |

The requested mixed export cut serialized size by 49.5% and session peak by
382 MiB, while measured peak inference memory was effectively unchanged.
Median latency rose 69.0%. The encoder-only control incurred most of the
latency increase while preserving mean IoU on this sample. Its substantially
higher inference peak shows that reducing storage precision does not guarantee
a smaller CUDA EP process peak. These measurements do not identify which
runtime allocations account for that difference.

The CUDA EP profile confirms FP16 encoder inputs to Conv, Gemm and MatMul.
The decoder still executes floating-point Conv and Gemm with Q/DQ kernels.
It also runs 69 bias DequantizeLinear nodes on CPU and the runtime inserts
69 copies. The trace contains no integer Conv or Gemm kernel. All outputs
were finite. ORT hit its recurring teardown allocator error after the
timing, memory, accuracy and traces had been saved.

The exported graph and calibration manifest are local under `onnx_perf/`.
The optimized FP32 preset remains the reference for this backend.

## Selective INT8 SwinV2 plus INT8 decoder

The selective graph replaces the encoder-wide FP16 policy with signed INT8
QDQ on the 16 MLP Gemm projections in SwinV2 stages 3 and 4. Attention,
normalization, patch merging and all remaining encoder operations retain
FP32. It uses the same 69 decoder Conv/Gemm targets and the same calibration
images as the preceding mixed export. The encoder-only control splices the
same calibrated encoder into the original FP32 tail.

| Export | ONNX size | Session peak VRAM | Inference peak VRAM | Median CUDA time | Mean IoU |
|---|---:|---:|---:|---:|---:|
| Optimized FP32 | 232.85 MiB | 634 MiB | 2,170 MiB | 583.44 ms | 0.6766 |
| Late SwinV2 MLPs only in INT8 | 185.93 MiB | 392 MiB | 2,184 MiB | 592.90 ms | 0.6664 |
| Late MLPs and decoder in INT8 | 180.56 MiB | 376 MiB | 2,168 MiB | 641.69 ms | 0.4595 |

The combined graph is 22.5% smaller than FP32 and adds 10.0% latency. Its
inference VRAM peak is effectively unchanged. The encoder-only control
lost about one mean IoU point on the same 12 images. Adding the decoder
quantization to that encoder lost a further 20.68 points. CUDA EP still
ran floating-point Conv/Gemm, with 85 CPU bias dequantizations and 85
host-to-device copies for the combination, versus 16 each for the
encoder-only control. ORT raised its allocator error during teardown
after saving the results.

```bash
PYTHONPATH=/tmp/sbs-k192-ort OMP_NUM_THREADS=4 .venv/bin/python -u \
    -m onnx_perf.quantize_swin_decoder "$DIS_ROOT/DIS-TR/im" --encoder int8-late-mlp
PYTHONPATH=/tmp/sbs-k192-ort .venv/bin/python -m analysis.onnx_mixed_precision.encoder_control \
    onnx_perf/optimized.onnx onnx_perf/optimized_selective_int8.onnx \
    /tmp/sbs-int8-encoder-control.onnx
```

## Reproduction

```bash
PYTHONPATH=/tmp/sbs-k192-ort OMP_NUM_THREADS=4 .venv/bin/python -u \
    -m onnx_perf.quantize_swin_decoder "$DIS_ROOT/DIS-TR/im"
```

Use the isolated GPU ORT install described in the
[K=192 comparison](../tensorrt_k192_comparison/README.md). Run each model
in its own process outside the sandbox.

```bash
PYTHONPATH=/tmp/sbs-k192-ort OMP_NUM_THREADS=4 .venv/bin/python -u \
    -m analysis.onnx_mixed_precision.benchmark "$model" "$DIS_ROOT/DIS-TE1" "$out"
```
