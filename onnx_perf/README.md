# ONNX and runtime performance experiments

Run these commands from the project root. The main exporter remains `export_onnx.py`.
This package contains PyTorch runtime experiments, ONNX graph transformations and
CUDA/TensorRT benchmarking, detailed engine profiling, real-image equivalence checks,
and the existing ten-sample QAT/INT8 experiment.

## Default optimized FP32 preset

The canonical optimized export is [`optimized.onnx`](./optimized.onnx). It uses
`checkpoints/baseline_dis/best.pt`, batch one with 1024×1024 NCHW input, K=192
and opset 21. Regenerate it with either entry point.

```bash
.venv/bin/python export_onnx.py --preset optimized
.venv/bin/python -m onnx_perf.optimized_export
```

Both commands accept `--checkpoint` for another compatible SwinV2-T checkpoint
and `--output` for an explicit destination. Other checkpoints default to a sibling
`*.optimized.onnx` so they do not overwrite the canonical export. The optimized
preset targets CUDA EP and includes dense Swin with frozen constants, geometry
folding, decoder gate and residual-scale folding, selected-only patch gather,
split refiner projection, trimmed halo and live-region convolutions, and the
InstanceNormalization detail-stem lowering. The final CUDA EP artifact measured
584.38 ms versus 633.77 ms for the original compatible export, with identical
masks on the three CUDA real-image checks. InstanceNormalization previously
showed a one-pixel difference on a CPU EP test. The current artifact SHA256 is
`194e8a00c59ef86345317ae7191391df34531a05f30a25a42ee80de12c3f3aa5`.
[Benchmark and equivalence results](../analysis/onnx_fp32_combined/README.md)

The ONNX artifact follows the repository's ignored-model convention. The preset
and its regeneration code live under `onnx_perf/`.

## Mixed FP16 SwinV2 and static INT8 decoder trial

[`optimized_fp16_int8.onnx`](./optimized_fp16_int8.onnx) is the experimental
mixed graph derived from the optimized preset. It uses signed static QDQ on
the 69 decoder Conv/Gemm nodes after MinMax calibration on 24 DIS-TR images.
See the [mixed precision benchmark](../analysis/onnx_mixed_precision/README.md)
for the calibration command, actual CUDA EP operator placement, latency,
memory and accuracy results.

Use `--encoder int8-late-mlp` to generate
[`optimized_selective_int8.onnx`](./optimized_selective_int8.onnx). This variant
uses signed QDQ for the last two SwinV2 stages' MLP Gemms and the same decoder
targets. The remaining encoder stays in FP32.

```bash
.venv/bin/python -m onnx_perf.runtime_optimization --help
.venv/bin/python -m onnx_perf.runtime_onnx --help
.venv/bin/python -m onnx_perf.runtime_trtexec --help
.venv/bin/python -m onnx_perf.runtime_validation
.venv/bin/python -m onnx_perf.quantize_qat --help
.venv/bin/python -m onnx_perf.quantize_static --help
.venv/bin/python -m unittest onnx_perf.tests.test_runtime_attention
```

Default checkpoints come from the project's `checkpoints/` directory. Runtime results,
exports, profiles and engine caches live in `onnx_perf/runtime_results/`; QAT outputs live
in `onnx_perf/quantized/`. Explicit CLI paths are relative to the current working directory.
Use module invocation (`python -m onnx_perf...`) rather than executing package files directly.

GPU ORT paths preload CUDA/cuDNN libraries with `ort.preload_dlls(directory="")`
before creating sessions, selecting the NVIDIA site-packages library search.
The shared runtime loader also loads TensorRT libraries for TensorRT runs;
CUDA-only speed tests do not require the TensorRT Python packages. Preloading
does not install missing libraries or resolve incompatible library versions.

See [the optimization report](./RUNTIME_OPTIMIZATION_REPORT.md) for measurements and
reproduction commands. Existing raw measurement files retain their original paths and
commands as historical provenance; moving them does not represent a new benchmark run.

Static signed INT8 calibration of the current EfficientViT-B2 checkpoint, without training:

```bash
.venv/bin/python -m onnx_perf.quantize_static
```

This exports and checks FP32 ONNX against PyTorch, calibrates 64 seeded DIS-TR images,
quantizes Conv/MatMul/Gemm with symmetric QInt8 activations and per-channel QInt8 weights,
benchmarks FP32 and QInt8 on CPU and CUDA, and evaluates QInt8 on all 500 DIS-TE1 images.
Other operators remain floating point. The export disables ONNXScript optimization to
preserve EfficientViT's small attention denominator epsilon. Nonoverlapping Col2Im is
lowered to equivalent reshape/transpose operations for CUDA support.
Runtime sessions disable `QDQPropagationTransformer` because ONNX Runtime 1.29.0 otherwise
creates a QuantizeLinear node with inconsistent INT8 output and UINT8 zero-point types.
Other optimization and kernel fusion passes remain enabled.

Results, calibration provenance, ONNX artifacts, and provider placement profiles default to
`onnx_perf/runtime_results/efficientvit_static_int8/`. Timing includes host input/output
transfers and excludes image preprocessing. Profiling ends before warm-up/timing. CUDA
sessions permit CPU fallback; inspect the recorded operator placement before interpreting
the result as GPU INT8 acceleration. Defaults are four CPU threads, five warm-ups, and
30 timed forwards cycling over five real images. `--model` selects benchmark models;
`--accuracy-model` selects accuracy models and defaults to QInt8 only.
Use `--stage export`, `--stage quantize`,
`--stage benchmark`, or `--stage evaluate` to run separate stages. CUDA calibration and
evaluation require actual GPU visibility in the project virtual environment. Calibration
defaults to CPU with the requested thread count because the augmented calibration graph
exceeds the GTX 1650 Ti's available VRAM. `--calibration-provider cuda` is available for
devices with sufficient memory.

See [the EfficientViT static INT8 report](./STATIC_INT8_REPORT.md) for measured latency,
provider placement, calibration provenance, and TE1 accuracy against the supplied FP32 baseline.

Benchmark both preserved exports with TensorRT EP, using the same timing convention:

```bash
.venv/bin/python -u -m onnx_perf.benchmark_static_trt
.venv/bin/python -u -m onnx_perf.benchmark_static_trt --verify-cached
```

The first command builds/caches engines and records steady-state latency separately from
compilation time. FP16 is disabled, and the QInt8 run uses its existing QDQ scales.
The second command inspects the cached engines, captures actual GPU kernel names, and
checks one output frame against CUDA EP without rerunning accuracy evaluation.
Timing includes any CPU fallback and transfers. Results, engines, profiles, and kernel
traces are stored alongside the static INT8 experiment; both commands require GPU access.


## OpenCL iGPU benchmark of the canonical DIS checkpoint

`benchmark_opencl` exports fresh batch-one FP32 graphs from
`checkpoints/baseline_dis/best.pt`, using explicit `primary_tiles` values 128, 192,
and 256. Existing ONNX files are never reused. Export uses CPU only and disables
ONNXScript optimization to preserve the attention denominator epsilon. Each K has
its own model and checkpoint/model SHA256 manifest under
`analysis/opencl_baseline_dis/`. Export refuses to overwrite an existing K directory;
use a new `--output-dir` for another export set.

The supplied wheel is a plugin, not a replacement runtime. Install its pinned
ONNX Runtime 1.23.2 and PyOpenCL dependencies into the Python 3.12 environment:

```bash
.venv/bin/python -m pip install ./onnx_perf/onnxruntime_opencl-0.1.0-cp312-cp312-linux_x86_64.whl
```

Export separately from performance testing:

```bash
.venv/bin/python -m onnx_perf.benchmark_opencl --stage export
```

When ready to benchmark, enumerate devices and select the iGPU's numeric ID from
the reported name/vendor/platform. IDs must not be assumed to identify the same
GPU across driver changes. These commands need access to the host OpenCL driver
and GPU device nodes (run outside the sandbox if necessary):

```bash
.venv/bin/python -m onnx_perf.benchmark_opencl --stage devices
# Replace 0 below with the iGPU ID reported above.
.venv/bin/python -m onnx_perf.benchmark_opencl --stage benchmark --device-id 0
```

The benchmark checks export hashes and compares OpenCL logits with eager
PyTorch on the same seeded random input, and fails on numerical mismatch
(default atol/rtol 1e-3). It records OpenCL latency samples, mean, median, p95,
throughput, session setup time, runtime/device metadata and provider placement.
Profiling ends before warmup/timing. Defaults are four CPU threads, five warmups
and 30 measured OpenCL forwards per K. Timing includes host transfers and any
CPU fallback but excludes preprocessing, export, validation and session setup.
CPU fallback is allowed for unsupported operators; no OpenCL node execution is
an error. Inspect the saved profiles before interpreting mixed execution as GPU
acceleration. `disable_fallback()` prevents runtime retry with a different EP;
it does not prohibit planned CPU graph partitions.

This is a synthetic model latency test, not a dataset accuracy evaluation or an
image-loading benchmark. Unsupported operators, driver issues, or numerical
mismatch may still prevent execution; no benchmark result is claimed until run.
A failure report is retained and the command exits unsuccessfully. Benchmark
reports are saved in separate `k*/runs/<UTC timestamp>/` directories for each repeat. `--k` can restrict a run to selected budgets.


### Diagnosing the native abort

The `std::vector<onnxruntime::EpNode*>` assertion is a native out-of-range access.
The warning text alone does not identify its caller or establish whether CPU
or OpenCL session initialization failed. A native backtrace is needed.
`initialize` constructs a single session without loading PyTorch, running model
inference, or collecting performance measurements. Start with the original graph
and original optimization setting to preserve the reproducer:

```bash
.venv/bin/python -m onnx_perf.benchmark_opencl --stage initialize --k 128 --backend cpu
gdb --batch -ex run -ex 'thread apply all bt' --args .venv/bin/python -m onnx_perf.benchmark_opencl --stage initialize --k 128 --backend opencl --device-id 0 > analysis/opencl_baseline_dis/native_backtrace.log 2>&1
```

If CPU initialization also aborts, use `--backend cpu` in the GDB command.
`--optimization disabled` is an optional controlled comparison, not a confirmed
fix. Defaults remain the original graph with all ORT optimizations enabled.
Benchmark reports now persist the current phase before session construction and
validation, and save completed backend results before moving to the next backend.
A native abort cannot run Python exception handlers or `finally` blocks, so the
last persisted phase is the useful record in that case.

Optional `--stage prepare` replaces CastLike with explicit Cast using inferred
static target types and writes separate `model_prepared.onnx` files. These have
already been prepared and checked for all three K values. Select them explicitly
with `--graph prepared`; they are not the default and are not a proven abort fix.


The captured backtrace now identifies the plugin's Clip compilation path calling
`ValueInfo_GetValueProducer` via `ValueInfoIsPresentNodeInput` before the ORT
assertion. See `analysis/opencl_baseline_dis/abort_findings.md` for symbolization.
Separate Clip-free graphs have been prepared for all three K values. They lower
Clip to Max/Min while preserving missing bounds; original exports are retained.
Check initialization first, without inference or timing:

```bash
.venv/bin/python -m onnx_perf.benchmark_opencl --stage initialize --k 128 --backend opencl --device-id 0 --graph clip_safe
```

If initialization succeeds, the existing benchmark can validate and time these
graphs with `--stage benchmark --device-id 0 --graph clip_safe`. This workaround
bypasses the observed compiler path; it has not yet been verified at runtime.
`--stage prepare-clip` creates these variants for a fresh export set.


The OpenCL benchmark no longer creates or times a CPU ONNX session. CPU ONNX
performance is covered separately. Eager PyTorch still runs on CPU solely to
produce a numerical reference; planned CPU fallback inside the OpenCL session
remains enabled and is included in its reported time. `--backend` applies only
to the initialization diagnostic.

The user-run Clip-free K=128 benchmark subsequently lost its AMD GPU context
with a hard recovery during `opencl_validation`, the first OpenCL inference.
Initialization success therefore does not establish executable model support.
This failure has no valid OpenCL latency or correctness result. The driver
message does not distinguish a bad kernel, a driver fault, a timeout, or resource
pressure. Further diagnosis should isolate execution before another full sweep.

## Local OpenCL implementation

The imported implementation and local fixes live in
[`onnxruntime_opencl/`](./onnxruntime_opencl/LOCAL_CHANGES.md). Build with:

```bash
bash onnx_perf/onnxruntime_opencl/scripts/build_local.sh
```

The OpenCL runner now defaults to this local shared library and records its
SHA256. It fails if the library has not been built; it does not silently use
the old wheel. The Python wrapper and ONNX Runtime dependencies from the wheel
are still required. `--plugin-library` overrides the shared library selection.
Use the original graphs (`--graph original`, the default) with the local Clip
fix. The earlier graph variants and traces remain as historical diagnostics.
See the local implementation notes for dependency setup, algorithm tradeoffs,
and focused validation commands.

## TensorRT mixed FP16 and full-FP16 graph evaluation

`benchmark_precision` prepares cached SwinV2 exports from the canonical
`checkpoints/baseline_dis/best.pt`, including the historical static-geometry
folding path. It includes FP32 baselines (`cpu-fp32`, `cuda-fp32`, `trt-fp32`) plus these
precision configurations:

- `trt-mixed`: FP32 graph and FP32 input/output, TensorRT FP16 tactics enabled.
- `cuda-fp16`: FP16 graph, weights, input/output, executed through CUDA EP.
- `trt-fp16`: the same FP16 graph and input/output through TensorRT EP, with FP16 enabled.

Run from the project root, with GPU access for the sweep:

```bash
.venv/bin/python -u -m onnx_perf.benchmark_precision --stage prepare
.venv/bin/python -u -m onnx_perf.benchmark_precision --stage sweep
```

Defaults cover K=128, 192 and 256 for every mode. The second command prints each
result, logit/probability errors, foreground-mask disagreement, provider placement,
and a final latency/FPS table. Full child logs and JSON reports are retained in
`analysis/onnx_precision_sweep/runs/<timestamp>/`. Each repeat gets a separate
run directory; TensorRT engines and tactic caches are reused outside that folder.
Preparation can resume hash-verified budgets. Changed checkpoint, versions, seed,
or preparation code require a new `--output-dir`.

For the direct comparison with the earlier K=192 measurements, restrict both
commands with `--k 192`. For separate precision sweeps after preparation:

```bash
.venv/bin/python -u -m onnx_perf.benchmark_precision --stage sweep --mode trt-mixed
.venv/bin/python -u -m onnx_perf.benchmark_precision --stage sweep --mode cuda-fp16 trt-fp16
```

The existing isolated GPU ORT installation is selected automatically when present
at `analysis/onnx_cpu_cuda_trt_sweep/ort_gpu`; `--ort-root` can override it. The
installed OpenCL runtime and original checkpoint are unchanged. No additional
float16-conversion package is required: conversion uses ORT's bundled transformer
utility, with an empty operator blocklist and FP16 graph input/output. Unlike the
converter's default policy, TopK and other ordinary data operators are not kept
in FP32 by an accuracy blocklist.

“Full FP16” describes graph data types, not a guarantee that every hardware
instruction or accumulation is FP16. Schema-required FP32 control inputs (such
as Resize scales), normalization stash/accumulation rules, and backend internal
accumulation can remain FP32. The converter clamps tiny nonzero FP32 constants
to the smallest FP16 subnormal (about 5.96e-8), and large finite constants to
65504. Conversion policy and initializer type counts are saved in the manifests.
These changes can affect numerical guards and therefore must be evaluated.

All modes compare against eager FP32 on the same seeded synthetic image. The
full-FP16 graph receives the FP16-rounded version of that image. Default reference
tolerances are atol=rtol=1e-3. Finite precision differences print `FP32 tolerance
NOT MET` but still allow performance measurement; nonfinite outputs suppress timing
and fail the case. Add `--require-close` to reject finite tolerance failures before
timing. This is a numerical smoke check, not a dataset segmentation-accuracy test.

Timing uses five warmups and 30 synchronous forwards, includes host input/output
transfers and any fallback, and excludes preprocessing, export, profiling and
engine construction. Defaults are eight threads for the CPU baseline, four for GPU cases, and
512 MiB TensorRT workspace.
Use `--threads`, `--warmup`, `--iterations`, or `--workspace-mb` to override them.
Precision modes have separate engines and versioned cache directories. Fallback
is recorded, and a run fails if the requested provider executes no nodes. The new memory path has CPU-only sampler unit coverage;
ONNX inference and GPU memory sampling have not been run by the agent.


## ONNX process memory logging

The precision runner now logs memory by default for all six modes at K=128/192/256
(18 cases). Run from the project root:

```bash
.venv/bin/python -u -m onnx_perf.benchmark_precision --stage prepare
.venv/bin/python -u -m onnx_perf.benchmark_precision --stage sweep --cold-cache
```

`prepare` reuses hash-verified completed exports from the stopped sweep, and
completes missing budgets. The old whole-module preparation fingerprint is
migrated to a preparation-function fingerprint after verifying the unchanged
checkpoint, seed, environment, and folding/specialization code. A copy of the
legacy provenance is retained. Benchmark-only logging changes therefore do not
force model re-export. Every sweep creates a new timestamped results directory.

Memory is observed by a separate process using psutil for the benchmark process's
RSS and NVML for its CUDA compute-process VRAM. This captures allocations made
by ORT and TensorRT outside PyTorch's allocator. It records per-device UUID/name,
process VRAM, and total device-used memory as separate fields. Total device-used
memory includes other applications and is not attributed to this benchmark.
The observer's own host memory and external compiler child-process RSS are not
included in the benchmark process's RSS.

Phases are baseline, setup (including context/library/session/engine setup),
first forward (including possible lazy builds/autotuning), numerical validation,
warmup, and steady-state inference. JSON reports retain phase start/end values,
sampled absolute peaks, increments over phase baselines, per-device GPU peaks,
and the Linux process-lifetime RSS high-water mark. The latter is cumulative,
not a separate per-phase peak. Raw timestamped samples are in `memory.jsonl`;
`memory.json` summarizes them and is embedded in `report.json`.

Polling runs every 50 ms by default and continues even if native engine creation
holds the main Python GIL. Peaks are sampled lower bounds; very short spikes can
be missed. Sampling is paused during all timed forwards, then resumed for five
additional untimed forwards to measure warmed steady-state memory. This makes
memory collection and latency independent passes within the same isolated case
process. The printed results include FPS, numerical differences, and setup,
first-forward and steady-state RSS/VRAM peaks in MiB.

`--cold-cache` creates fresh per-case engine and tactic-cache directories for true
engine-construction measurements, while preserving previous caches. This can
take much longer than a cached run. Without it, existing versioned caches are
reused and reports distinguish cache-load/partial-build setup from cold builds.
First-forward memory is recorded regardless of where compilation occurs.

Memory dependencies are installed in the current environment. For another setup:

```bash
.venv/bin/python -m pip install -r onnx_perf/requirements-memory.txt
```

Use `--memory-interval-ms 20` for denser sampling or `--memory-iterations 10` for a
longer untimed inference observation. `--no-memory` disables the observer for a
latency-only sweep. GPU cases require working NVML compute-process memory support;
initialization/query errors fail the case rather than silently recording zero.
CPU cases need only psutil and report VRAM as unavailable. To repeat just the
precision configurations, pass `--mode trt-mixed cuda-fp16 trt-fp16` to the sweep.
FP32 baselines must meet the reference tolerance; reduced-precision differences
are printed and can still be timed when finite, unless `--require-close` is set.


## Repairing the legacy full-FP16 normalization failure

A prior conversion path converted the graph after ORT basic preprocessing had
expanded GroupNormalization into primitive operations. That incorrectly converted
its required FP32 statistics casts/reductions to FP16, producing nonfinite detail
features and then nonfinite refined pixels. Full-FP16 conversion now runs on the
saved geometry graph before that expansion, preserving the ONNX `stash_type=1`
accumulation rule while retaining FP16 model data, weights and I/O.

For prepared exports from the failed run, repair only the FP16 variants:

```bash
.venv/bin/python -u -m onnx_perf.benchmark_precision --stage repair-fp16
.venv/bin/python -u -m onnx_perf.benchmark_precision --stage sweep --mode cuda-fp16 trt-fp16
```

The repair verifies the checkpoint/environment and existing FP32/reference hashes,
uses `models/k*/geometry.onnx`, writes `fp16_stash.onnx`, and backs up old manifests.
It preserves `fp16.onnx` and prior reports so failed runs remain inspectable.
FP32 and mixed-precision model files are unchanged. The conversion policy and
preparation fingerprints are versioned; stale FP16 variants are rejected with a
repair instruction. A partial preparation can be repaired first and completed
with `--stage prepare` afterward. The existing engine-cache keys contain model
hashes, so the repaired FP16 models get separate engines automatically.

The CUDA provider option for full-FP16 graphs permits the default cuDNN plan
selection (`use_tf32=1`). ORT's [cuDNN plan-selection implementation](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/providers/cuda/nn/conv.cc)
uses the disabled-TF32 setting to filter tensor-core execution plans and can
retry with a relaxed plan after an error. FP32/mixed graph cases retain
`use_tf32=0`. The target GTX 1650 Ti has no TF32 hardware. This setting eliminated
the frontend plan errors during the corrected CUDA checks; preserving FP32
normalization statistics independently fixed the nonfinite outputs even before
changing that setting.

Focused checks, not a latency sweep, validated corrected CUDA forwards for all
three K budgets on the saved synthetic input. All were finite with zero mask
threshold disagreement, while FP32 logit tolerances still failed, which remains
visible in the reports. This does not establish real-image segmentation accuracy.
Diagnostics and regression results are in `analysis/fp16_nonfinite_fix/`.
TensorRT K=128 also produced finite output with zero threshold disagreement;
profiling showed one TensorRT partition executing the graph. Its maximum logit
error was 0.2034, so strict FP32 equivalence still fails. TensorRT K=192/256
remain for the sweep. The cold validation engine build took about 17 minutes.
