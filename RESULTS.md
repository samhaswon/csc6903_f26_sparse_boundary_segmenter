# Results

Finalized (or close) results for models

# Sparse Boundary Segmenter

## Inference Performance (GTX 1650 Ti, static tiles, PyTorch)

Setup:
```
PyTorch: 2.10.0+cu130; CUDA runtime: 13.0
Device: cuda; precision: FP32
GPU: NVIDIA GeForce GTX 1650 Ti
TF32: matmul=False, cuDNN=True
```

This is using the DIS5K training set, as the model has multiple levels of sparsity, so it depends 
on the given data. Tile count is 192.

### Eager execution

```
CPU fp32 eager
  images:          300
  warm-up:         15.043 s
  model total:     1611.070 s
  mean latency:    5370.234 ms/image
  median latency:  5362.293 ms/image
  p95 latency:     5590.618 ms/image
  throughput:      0.186 images/s
  warm-up process RSS: 1111.9 MiB
  inference process RSS: 1112.0 MiB
  process lifetime peak RSS: 2032.3 MiB
  GPU memory:      N/A (CPU execution)
```

```
CUDA fp32 eager
  images:          300
  warm-up:         14.872 s
  model total:     207.625 s
  mean latency:    692.083 ms/image
  median latency:  692.420 ms/image
  p95 latency:     694.822 ms/image
  throughput:      1.445 images/s
  warm-up peak allocated: 3459.1 MiB
  warm-up peak reserved:  3518.0 MiB
  inference peak allocated: 1117.8 MiB
  inference peak reserved:  1472.0 MiB
```

```
CUDA amp-fp16 eager
  images:          2,000
  warm-up:         183.427 s
  model total:     2281.764 s
  mean latency:    1140.882 ms/image
  median latency:  1140.925 ms/image
  p95 latency:     1142.796 ms/image
  throughput:      0.877 images/s
  warm-up peak allocated: 2929.0 MiB
  warm-up peak reserved:  3030.0 MiB
  inference peak allocated: 830.9 MiB
  inference peak reserved:  1142.0 MiB
```

```
CUDA static-fp16 eager
  images:          2,000
  warm-up:         182.575 s
  model total:     2155.132 s
  mean latency:    1077.566 ms/image
  median latency:  1077.652 ms/image
  p95 latency:     1079.371 ms/image
  throughput:      0.928 images/s
  warm-up peak allocated: 2654.9 MiB
  warm-up peak reserved:  2676.0 MiB
  inference peak allocated: 563.4 MiB
  inference peak reserved:  744.0 MiB
```

### Compiled

1.327x

```
CPU fp32 compiled
  images:          300
  warm-up:         19.638 s
  model total:     1264.876 s
  mean latency:    4216.252 ms/image
  median latency:  4187.909 ms/image
  p95 latency:     4361.207 ms/image
  throughput:      0.237 images/s
  warm-up process RSS: 1201.9 MiB
  inference process RSS: 1243.9 MiB
  process lifetime peak RSS: 2032.3 MiB
  GPU memory:      N/A (CPU execution)
```

Compiled speedup: 1.320x

```
CUDA fp32 compiled
  images:          300
  warm-up:         61.198 s
  model total:     157.326 s
  mean latency:    524.419 ms/image
  median latency:  513.479 ms/image
  p95 latency:     515.371 ms/image
  throughput:      1.907 images/s
  warm-up peak allocated: 3439.1 MiB
  warm-up peak reserved:  3490.0 MiB
  inference peak allocated: 812.6 MiB
  inference peak reserved:  1480.0 MiB
```

amp-fp16 compiled speedup: 1.223x

```
CUDA amp-fp16 compiled
  images:          2,000
  warm-up:         96.026 s
  model total:     1866.318 s
  mean latency:    933.159 ms/image
  median latency:  931.541 ms/image
  p95 latency:     932.385 ms/image
  throughput:      1.072 images/s
  warm-up peak allocated: 1438.4 MiB
  warm-up peak reserved:  1570.0 MiB
  inference peak allocated: 643.0 MiB
  inference peak reserved:  1006.0 MiB
```

static-fp16 compiled speedup: 1.137x

```
CUDA static-fp16 compiled
  images:          2,000
  warm-up:         92.573 s
  model total:     1894.799 s
  mean latency:    947.400 ms/image
  median latency:  945.410 ms/image
  p95 latency:     946.141 ms/image
  throughput:      1.056 images/s
  warm-up peak allocated: 1376.1 MiB
  warm-up peak reserved:  1486.0 MiB
  inference peak allocated: 411.9 MiB
  inference peak reserved:  760.0 MiB
```

## Inference Performance (GTX 1650 Ti, static tiles, PyTorch, recurrent)

Same as above, but recurrent and fewer images (time), so K=192,3072 with micro batch size 256. 
That makes the memory usage slightly higher, but it goes a little faster. I could even push the
micro batch size even higher if I really wanted.

### Eager

```
cuda fp32 recurrent
  images:          200
  warm-up:         36.978 s
  model total:     1165.046 s
  mean latency:    5825.229 ms/image
  median latency:  5832.251 ms/image
  p95 latency:     5846.584 ms/image
  throughput:      0.172 images/s
  warm-up peak allocated: 3308.2 MiB
  warm-up peak reserved:  3568.0 MiB
  inference peak allocated: 1547.7 MiB
  inference peak reserved:  2198.0 MiB
  Memory is process-local PyTorch allocator usage, including model weights, inputs, outputs, and compiled graph pools. Reserved memory includes cached blocks from warm-up; CUDA context and external allocations are excluded.
Resolutions: [1024, 4096], recurrent tile fraction: 0.1875, tile batch size: 256
```

### Compiled

```
cuda fp32 recurrent (compiled encoder)
  images:          200
  warm-up:         81.047 s
  model total:     1156.199 s
  mean latency:    5780.994 ms/image
  median latency:  5790.828 ms/image
  p95 latency:     5797.981 ms/image
  throughput:      0.173 images/s
  warm-up peak allocated: 3270.1 MiB
  warm-up peak reserved:  3474.0 MiB
  inference peak allocated: 1548.4 MiB
  inference peak reserved:  2190.0 MiB
```

## Inference Performance (ORT 1.29.0, R7 4800H, GTX 1650 Ti)

All times are in ms.

| K | CPU | CUDA EP | TensorRT EP |
|---|---:|---:|---:|
| 128 | 2,599.1 | 570.1 | 295.6 |
| 192 | 2,920.6 | 642.5 | 337.9 |
| 256 | 3,312.7 | 715.6 | 381.9 |

Increasing CPU threads:

| K | 4 threads | 8 threads |
|---|---:|---:|
| 128 | 2,912.8 ms | 2,599.1 ms |
| 192 | 3,275.0 ms | 2,920.6 ms |
| 256 | 3,718.5 ms | 3,312.7 ms |

```
Running k128_cpu-fp32; engine build may take several minutes
K=128 cpu-fp32: median 2367.527 ms, 0.418 images/s; FP32 tolerance PASS
  max/mean logit error 0.000224113/8.31088e-06; mask disagreement 0.000000%; max probability error 1.81724e-07
  placement: {'CPUExecutionProvider': 1035}
  setup sampled peaks: RSS 1068.7 MiB; process VRAM n/a MiB
  first_forward sampled peaks: RSS 2353.8 MiB; process VRAM n/a MiB
  validation sampled peaks: RSS 2371.1 MiB; process VRAM n/a MiB
  warmup sampled peaks: RSS 3636.2 MiB; process VRAM n/a MiB
  steady_state sampled peaks: RSS 3636.5 MiB; process VRAM n/a MiB
Running k192_cpu-fp32; engine build may take several minutes
K=192 cpu-fp32: median 2683.150 ms, 0.368 images/s; FP32 tolerance PASS
  max/mean logit error 0.000224113/9.954e-06; mask disagreement 0.000000%; max probability error 1.81724e-07
  placement: {'CPUExecutionProvider': 1035}
  setup sampled peaks: RSS 1068.6 MiB; process VRAM n/a MiB
  first_forward sampled peaks: RSS 2354.7 MiB; process VRAM n/a MiB
  validation sampled peaks: RSS 2368.0 MiB; process VRAM n/a MiB
  warmup sampled peaks: RSS 3632.7 MiB; process VRAM n/a MiB
  steady_state sampled peaks: RSS 3633.4 MiB; process VRAM n/a MiB
Running k256_cpu-fp32; engine build may take several minutes
K=256 cpu-fp32: median 2935.213 ms, 0.336 images/s; FP32 tolerance PASS
  max/mean logit error 0.000224113/1.15292e-05; mask disagreement 0.000000%; max probability error 1.81724e-07
  placement: {'CPUExecutionProvider': 1035}
  setup sampled peaks: RSS 1068.6 MiB; process VRAM n/a MiB
  first_forward sampled peaks: RSS 2552.3 MiB; process VRAM n/a MiB
  validation sampled peaks: RSS 2562.6 MiB; process VRAM n/a MiB
  warmup sampled peaks: RSS 3829.7 MiB; process VRAM n/a MiB
  steady_state sampled peaks: RSS 3830.4 MiB; process VRAM n/a MiB
Running k128_cuda-fp32; engine build may take several minutes
K=128 cuda-fp32: median 554.593 ms, 1.802 images/s; FP32 tolerance PASS
  max/mean logit error 4.673e-05/4.74172e-06; mask disagreement 0.000000%; max probability error 1.32713e-08
  placement: {'CUDAExecutionProvider': 1026}
  setup sampled peaks: RSS 1382.0 MiB; process VRAM 582.0 MiB
  first_forward sampled peaks: RSS 1674.7 MiB; process VRAM 2128.0 MiB
  validation sampled peaks: RSS 1700.7 MiB; process VRAM 2128.0 MiB
  warmup sampled peaks: RSS 1748.5 MiB; process VRAM 3622.0 MiB
  steady_state sampled peaks: RSS 1751.1 MiB; process VRAM 3622.0 MiB
Running k192_cuda-fp32; engine build may take several minutes
K=192 cuda-fp32: median 627.945 ms, 1.593 images/s; FP32 tolerance PASS
  max/mean logit error 4.673e-05/4.65833e-06; mask disagreement 0.000000%; max probability error 1.32713e-08
  placement: {'CUDAExecutionProvider': 1026}
  setup sampled peaks: RSS 1381.9 MiB; process VRAM 582.0 MiB
  first_forward sampled peaks: RSS 1674.6 MiB; process VRAM 2128.0 MiB
  validation sampled peaks: RSS 1699.8 MiB; process VRAM 2128.0 MiB
  warmup sampled peaks: RSS 1747.6 MiB; process VRAM 3622.0 MiB
  steady_state sampled peaks: RSS 1750.4 MiB; process VRAM 3622.0 MiB
Running k256_cuda-fp32; engine build may take several minutes
K=256 cuda-fp32: median 699.915 ms, 1.428 images/s; FP32 tolerance PASS
  max/mean logit error 4.673e-05/4.54771e-06; mask disagreement 0.000000%; max probability error 1.32713e-08
  placement: {'CUDAExecutionProvider': 1026}
  setup sampled peaks: RSS 1382.2 MiB; process VRAM 580.0 MiB
  first_forward sampled peaks: RSS 1674.6 MiB; process VRAM 2126.0 MiB
  validation sampled peaks: RSS 1700.6 MiB; process VRAM 2126.0 MiB
  warmup sampled peaks: RSS 1748.4 MiB; process VRAM 3620.0 MiB
  steady_state sampled peaks: RSS 1751.0 MiB; process VRAM 3620.0 MiB
Running k128_trt-fp32; engine build may take several minutes
K=128 trt-fp32: median 296.284 ms, 3.374 images/s; FP32 tolerance PASS
  max/mean logit error 3.24249e-05/4.72674e-06; mask disagreement 0.000000%; max probability error 6.75209e-09
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 3610.6 MiB; process VRAM 1822.0 MiB
  first_forward sampled peaks: RSS 3244.6 MiB; process VRAM 1440.0 MiB
  validation sampled peaks: RSS 3248.4 MiB; process VRAM 1440.0 MiB
  warmup sampled peaks: RSS 3248.4 MiB; process VRAM 1440.0 MiB
  steady_state sampled peaks: RSS 3248.9 MiB; process VRAM 1440.0 MiB
Running k192_trt-fp32; engine build may take several minutes
K=192 trt-fp32: median 337.992 ms, 2.957 images/s; FP32 tolerance PASS
  max/mean logit error 3.05176e-05/4.7208e-06; mask disagreement 0.000000%; max probability error 1.5134e-08
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 3606.3 MiB; process VRAM 1822.0 MiB
  first_forward sampled peaks: RSS 3240.5 MiB; process VRAM 1440.0 MiB
  validation sampled peaks: RSS 3244.3 MiB; process VRAM 1440.0 MiB
  warmup sampled peaks: RSS 3244.3 MiB; process VRAM 1440.0 MiB
  steady_state sampled peaks: RSS 3244.8 MiB; process VRAM 1440.0 MiB
Running k256_trt-fp32; engine build may take several minutes
K=256 trt-fp32: median 382.278 ms, 2.615 images/s; FP32 tolerance PASS
  max/mean logit error 3.24249e-05/4.53661e-06; mask disagreement 0.000000%; max probability error 7.91624e-09
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 3607.9 MiB; process VRAM 1822.0 MiB
  first_forward sampled peaks: RSS 3241.9 MiB; process VRAM 1602.0 MiB
  validation sampled peaks: RSS 3245.7 MiB; process VRAM 1602.0 MiB
  warmup sampled peaks: RSS 3245.7 MiB; process VRAM 1602.0 MiB
  steady_state sampled peaks: RSS 3247.0 MiB; process VRAM 1602.0 MiB
Running k128_trt-mixed; engine build may take several minutes
K=128 trt-mixed: median 238.325 ms, 4.197 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.202675/0.0353359; mask disagreement 0.000000%; max probability error 4.02287e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 5478.3 MiB; process VRAM 1666.0 MiB
  first_forward sampled peaks: RSS 5181.9 MiB; process VRAM 1164.0 MiB
  validation sampled peaks: RSS 5185.6 MiB; process VRAM 1164.0 MiB
  warmup sampled peaks: RSS 5185.6 MiB; process VRAM 1164.0 MiB
  steady_state sampled peaks: RSS 5186.0 MiB; process VRAM 1164.0 MiB
Running k192_trt-mixed; engine build may take several minutes
K=192 trt-mixed: median 264.568 ms, 3.779 images/s; FP32 tolerance NOT MET
  max/mean logit error 11.7909/0.0529654; mask disagreement 0.000000%; max probability error 5.75718e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 5480.6 MiB; process VRAM 1666.0 MiB
  first_forward sampled peaks: RSS 5184.2 MiB; process VRAM 1202.0 MiB
  validation sampled peaks: RSS 5187.9 MiB; process VRAM 1202.0 MiB
  warmup sampled peaks: RSS 5187.9 MiB; process VRAM 1202.0 MiB
  steady_state sampled peaks: RSS 5188.3 MiB; process VRAM 1202.0 MiB
Running k256_trt-mixed; engine build may take several minutes
K=256 trt-mixed: median 292.352 ms, 3.419 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.230881/0.0322136; mask disagreement 0.000000%; max probability error 4.70856e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 5482.2 MiB; process VRAM 1666.0 MiB
  first_forward sampled peaks: RSS 5185.8 MiB; process VRAM 1260.0 MiB
  validation sampled peaks: RSS 5189.5 MiB; process VRAM 1260.0 MiB
  warmup sampled peaks: RSS 5189.5 MiB; process VRAM 1260.0 MiB
  steady_state sampled peaks: RSS 5189.9 MiB; process VRAM 1260.0 MiB
Running k128_cuda-fp16; engine build may take several minutes
K=128 cuda-fp16: median 1269.074 ms, 0.787 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.0930862/0.0143118; mask disagreement 0.000000%; max probability error 3.05404e-05
  placement: {'CUDAExecutionProvider': 1052, 'CPUExecutionProvider': 4}
  setup sampled peaks: RSS 1183.8 MiB; process VRAM 196.0 MiB
  first_forward sampled peaks: RSS 1806.2 MiB; process VRAM 1104.0 MiB
  validation sampled peaks: RSS 1826.5 MiB; process VRAM 1104.0 MiB
  warmup sampled peaks: RSS 1861.2 MiB; process VRAM 2128.0 MiB
  steady_state sampled peaks: RSS 1861.4 MiB; process VRAM 2128.0 MiB
Running k192_cuda-fp16; engine build may take several minutes
K=192 cuda-fp16: median 1474.168 ms, 0.678 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.0930862/0.0140931; mask disagreement 0.000000%; max probability error 3.05404e-05
  placement: {'CUDAExecutionProvider': 1052, 'CPUExecutionProvider': 4}
  setup sampled peaks: RSS 1185.3 MiB; process VRAM 328.0 MiB
  first_forward sampled peaks: RSS 1888.6 MiB; process VRAM 2132.0 MiB
  validation sampled peaks: RSS 1908.9 MiB; process VRAM 2132.0 MiB
  warmup sampled peaks: RSS 1911.3 MiB; process VRAM 2132.0 MiB
  steady_state sampled peaks: RSS 1911.9 MiB; process VRAM 2132.0 MiB
Running k256_cuda-fp16; engine build may take several minutes
K=256 cuda-fp16: median 1679.599 ms, 0.595 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.0930862/0.0138535; mask disagreement 0.000000%; max probability error 3.05404e-05
  placement: {'CUDAExecutionProvider': 1052, 'CPUExecutionProvider': 4}
  setup sampled peaks: RSS 1185.1 MiB; process VRAM 330.0 MiB
  first_forward sampled peaks: RSS 1847.3 MiB; process VRAM 2134.0 MiB
  validation sampled peaks: RSS 1867.6 MiB; process VRAM 2134.0 MiB
  warmup sampled peaks: RSS 1870.0 MiB; process VRAM 2134.0 MiB
  steady_state sampled peaks: RSS 1870.5 MiB; process VRAM 2134.0 MiB
Running k128_trt-fp16; engine build may take several minutes
K=128 trt-fp16: median 214.732 ms, 4.658 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.207396/0.0341721; mask disagreement 0.000000%; max probability error 4.02287e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 5135.0 MiB; process VRAM 1340.0 MiB
  first_forward sampled peaks: RSS 4821.8 MiB; process VRAM 1224.0 MiB
  validation sampled peaks: RSS 4824.1 MiB; process VRAM 1224.0 MiB
  warmup sampled peaks: RSS 4824.1 MiB; process VRAM 1224.0 MiB
  steady_state sampled peaks: RSS 4824.3 MiB; process VRAM 1224.0 MiB
Running k192_trt-fp16; engine build may take several minutes
K=192 trt-fp16: median 239.905 ms, 4.167 images/s; FP32 tolerance NOT MET
  max/mean logit error 11.6909/0.0511443; mask disagreement 0.000000%; max probability error 3.96743e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 3299.3 MiB; process VRAM 1186.0 MiB
  first_forward sampled peaks: RSS 2986.0 MiB; process VRAM 1212.0 MiB
  validation sampled peaks: RSS 2988.4 MiB; process VRAM 1212.0 MiB
  warmup sampled peaks: RSS 2988.4 MiB; process VRAM 1212.0 MiB
  steady_state sampled peaks: RSS 2989.2 MiB; process VRAM 1212.0 MiB
Running k256_trt-fp16; engine build may take several minutes
K=256 trt-fp16: median 265.129 ms, 3.771 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.202364/0.0306248; mask disagreement 0.000000%; max probability error 3.96743e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 3303.3 MiB; process VRAM 1236.0 MiB
  first_forward sampled peaks: RSS 2990.1 MiB; process VRAM 1262.0 MiB
  validation sampled peaks: RSS 2992.4 MiB; process VRAM 1262.0 MiB
  warmup sampled peaks: RSS 2992.5 MiB; process VRAM 1262.0 MiB
  steady_state sampled peaks: RSS 2993.7 MiB; process VRAM 1262.0 MiB
```

## Inference Performance (RTX 3060, static tiles, PyTorch)

The CPU results are not included in this section as I had a research workload using too many cores to
get a reliable figure for the performance there. So it's "faster", but I don't have figures for how 
much it is apart from a guess. With that guess, I would say 1.2-2x faster.

### Eager

```
CUDA fp32 eager
  images:          2,000
  warm-up:         9.993 s
  model total:     573.374 s
  mean latency:    286.687 ms/image
  median latency:  286.296 ms/image
  p95 latency:     290.062 ms/image
  throughput:      3.488 images/s
  warm-up peak allocated: 6649.0 MiB
  warm-up peak reserved:  6676.0 MiB
  inference peak allocated: 1116.8 MiB
  inference peak reserved:  1470.0 MiB
```

```
CUDA amp-fp16 eager
  images:          2,000
  warm-up:         16.715 s
  model total:     343.457 s
  mean latency:    171.728 ms/image
  median latency:  171.495 ms/image
  p95 latency:     175.003 ms/image
  throughput:      5.823 images/s
  warm-up peak allocated: 2866.3 MiB
  warm-up peak reserved:  4502.0 MiB
  inference peak allocated: 766.8 MiB
  inference peak reserved:  2512.0 MiB
```

```
CUDA static-fp16 eager
  images:          2,000
  warm-up:         15.987 s
  model total:     277.504 s
  mean latency:    138.752 ms/image
  median latency:  138.507 ms/image
  p95 latency:     141.484 ms/image
  throughput:      7.207 images/s
  warm-up peak allocated: 2654.1 MiB
  warm-up peak reserved:  5256.0 MiB
  inference peak allocated: 562.7 MiB
  inference peak reserved:  3324.0 MiB
```

### Compiled

```
CUDA fp32 compiled
  images:          2,000
  warm-up:         226.381 s
  model total:     375.020 s
  mean latency:    187.510 ms/image
  median latency:  184.486 ms/image
  p95 latency:     190.679 ms/image
  throughput:      5.333 images/s
  warm-up peak allocated: 851.3 MiB
  warm-up peak reserved:  1686.0 MiB
  inference peak allocated: 813.1 MiB
  inference peak reserved:  1686.0 MiB
```

```
CUDA amp-fp16 compiled
  images:          2,000
  warm-up:         255.662 s
  model total:     172.507 s
  mean latency:    86.254 ms/image
  median latency:  82.677 ms/image
  p95 latency:     85.680 ms/image
  throughput:      11.594 images/s
  warm-up peak allocated: 1022.2 MiB
  warm-up peak reserved:  2730.0 MiB
  inference peak allocated: 659.3 MiB
  inference peak reserved:  2730.0 MiB
```

```
CUDA static-fp16 compiled
  images:          2,000
  warm-up:         278.970 s
  model total:     165.582 s
  mean latency:    82.791 ms/image
  median latency:  80.034 ms/image
  p95 latency:     83.146 ms/image
  throughput:      12.079 images/s
  warm-up peak allocated: 959.3 MiB
  warm-up peak reserved:  2676.0 MiB
  inference peak allocated: 596.9 MiB
  inference peak reserved:  2656.0 MiB
```

## Inference Performance (ORT 1.29.0, RTX 3060)

```
Running k128_cuda-fp32; engine build may take several minutes
K=128 cuda-fp32: median 220.390 ms, 4.529 images/s; FP32 tolerance PASS
  max/mean logit error 4.00543e-05/4.03855e-06; mask disagreement 0.000000%; max probability error 5.58794e-09
  placement: {'CUDAExecutionProvider': 1026}
  setup sampled peaks: RSS 1237.6 MiB; process VRAM 638.0 MiB
  first_forward sampled peaks: RSS 1767.6 MiB; process VRAM 2184.0 MiB
  validation sampled peaks: RSS 1787.7 MiB; process VRAM 2184.0 MiB
  warmup sampled peaks: RSS 1851.8 MiB; process VRAM 4232.0 MiB
  steady_state sampled peaks: RSS 1854.0 MiB; process VRAM 4232.0 MiB
Running k192_cuda-fp32; engine build may take several minutes
K=192 cuda-fp32: median 249.579 ms, 4.003 images/s; FP32 tolerance PASS
  max/mean logit error 4.00543e-05/3.96733e-06; mask disagreement 0.000000%; max probability error 5.58794e-09
  placement: {'CUDAExecutionProvider': 1026}
  setup sampled peaks: RSS 1241.5 MiB; process VRAM 632.0 MiB
  first_forward sampled peaks: RSS 1766.0 MiB; process VRAM 2178.0 MiB
  validation sampled peaks: RSS 1786.2 MiB; process VRAM 2178.0 MiB
  warmup sampled peaks: RSS 1850.3 MiB; process VRAM 4226.0 MiB
  steady_state sampled peaks: RSS 1852.5 MiB; process VRAM 4226.0 MiB
Running k256_cuda-fp32; engine build may take several minutes
K=256 cuda-fp32: median 282.702 ms, 3.523 images/s; FP32 tolerance PASS
  max/mean logit error 4.00543e-05/3.86926e-06; mask disagreement 0.000000%; max probability error 5.58794e-09
  placement: {'CUDAExecutionProvider': 1026}
  setup sampled peaks: RSS 1241.5 MiB; process VRAM 390.0 MiB
  first_forward sampled peaks: RSS 1765.9 MiB; process VRAM 2192.0 MiB
  validation sampled peaks: RSS 1786.1 MiB; process VRAM 2192.0 MiB
  warmup sampled peaks: RSS 1850.2 MiB; process VRAM 4240.0 MiB
  steady_state sampled peaks: RSS 1852.4 MiB; process VRAM 4240.0 MiB
Running k128_trt-fp32; engine build may take several minutes
K=128 trt-fp32: median 101.403 ms, 9.830 images/s; FP32 tolerance PASS
  max/mean logit error 0.0213175/0.00249598; mask disagreement 0.000000%; max probability error 1.16299e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 2576.1 MiB; process VRAM 1158.0 MiB
  first_forward sampled peaks: RSS 2320.5 MiB; process VRAM 1200.0 MiB
  validation sampled peaks: RSS 2323.1 MiB; process VRAM 1200.0 MiB
  warmup sampled peaks: RSS 2323.2 MiB; process VRAM 1200.0 MiB
  steady_state sampled peaks: RSS 2325.3 MiB; process VRAM 1200.0 MiB
Running k192_trt-fp32; engine build may take several minutes
K=192 trt-fp32: median 117.128 ms, 8.530 images/s; FP32 tolerance PASS
  max/mean logit error 0.0213175/0.00241706; mask disagreement 0.000000%; max probability error 1.16299e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 2576.1 MiB; process VRAM 1190.0 MiB
  first_forward sampled peaks: RSS 2320.5 MiB; process VRAM 1232.0 MiB
  validation sampled peaks: RSS 2323.2 MiB; process VRAM 1232.0 MiB
  warmup sampled peaks: RSS 2323.2 MiB; process VRAM 1232.0 MiB
  steady_state sampled peaks: RSS 2325.4 MiB; process VRAM 1232.0 MiB
Running k256_trt-fp32; engine build may take several minutes
K=256 trt-fp32: median 134.358 ms, 7.416 images/s; FP32 tolerance PASS
  max/mean logit error 0.020853/0.0023072; mask disagreement 0.000000%; max probability error 1.27126e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 2576.2 MiB; process VRAM 1352.0 MiB
  first_forward sampled peaks: RSS 2320.7 MiB; process VRAM 1394.0 MiB
  validation sampled peaks: RSS 2323.3 MiB; process VRAM 1394.0 MiB
  warmup sampled peaks: RSS 2323.4 MiB; process VRAM 1394.0 MiB
  steady_state sampled peaks: RSS 2325.9 MiB; process VRAM 1394.0 MiB
Running k128_trt-mixed; engine build may take several minutes
K=128 trt-mixed: median 50.349 ms, 19.722 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.159664/0.0257127; mask disagreement 0.000000%; max probability error 8.1786e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 2552.4 MiB; process VRAM 602.0 MiB
  first_forward sampled peaks: RSS 2347.9 MiB; process VRAM 644.0 MiB
  validation sampled peaks: RSS 2350.6 MiB; process VRAM 644.0 MiB
  warmup sampled peaks: RSS 2350.6 MiB; process VRAM 644.0 MiB
  steady_state sampled peaks: RSS 2350.9 MiB; process VRAM 644.0 MiB
Running k192_trt-mixed; engine build may take several minutes
K=192 trt-mixed: median 57.629 ms, 17.217 images/s; FP32 tolerance NOT MET
  max/mean logit error 11.7378/0.0438935; mask disagreement 0.000000%; max probability error 8.1786e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 4217.8 MiB; process VRAM 1128.0 MiB
  first_forward sampled peaks: RSS 3999.4 MiB; process VRAM 1028.0 MiB
  validation sampled peaks: RSS 4001.9 MiB; process VRAM 1028.0 MiB
  warmup sampled peaks: RSS 4001.9 MiB; process VRAM 1028.0 MiB
  steady_state sampled peaks: RSS 4002.1 MiB; process VRAM 1028.0 MiB
Running k256_trt-mixed; engine build may take several minutes
K=256 trt-mixed: median 65.114 ms, 15.300 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.159664/0.0245382; mask disagreement 0.000000%; max probability error 8.1786e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 4250.1 MiB; process VRAM 1352.0 MiB
  first_forward sampled peaks: RSS 3999.4 MiB; process VRAM 1126.0 MiB
  validation sampled peaks: RSS 4001.8 MiB; process VRAM 1126.0 MiB
  warmup sampled peaks: RSS 4001.8 MiB; process VRAM 1126.0 MiB
  steady_state sampled peaks: RSS 4002.1 MiB; process VRAM 1126.0 MiB
Running k128_cuda-fp16; engine build may take several minutes
K=128 cuda-fp16: median 118.228 ms, 8.417 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.0973587/0.0138002; mask disagreement 0.000000%; max probability error 1.54213e-05
  placement: {'CUDAExecutionProvider': 1052, 'CPUExecutionProvider': 4}
  setup sampled peaks: RSS 1079.5 MiB; process VRAM 374.0 MiB
  first_forward sampled peaks: RSS 2024.1 MiB; process VRAM 1160.0 MiB
  validation sampled peaks: RSS 2044.8 MiB; process VRAM 1160.0 MiB
  warmup sampled peaks: RSS 2077.1 MiB; process VRAM 2184.0 MiB
  steady_state sampled peaks: RSS 2077.3 MiB; process VRAM 2184.0 MiB
Running k192_cuda-fp16; engine build may take several minutes
K=192 cuda-fp16: median 136.257 ms, 7.310 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.0973587/0.0135857; mask disagreement 0.000000%; max probability error 1.54213e-05
  placement: {'CUDAExecutionProvider': 1052, 'CPUExecutionProvider': 4}
  setup sampled peaks: RSS 1079.2 MiB; process VRAM 374.0 MiB
  first_forward sampled peaks: RSS 1986.5 MiB; process VRAM 1160.0 MiB
  validation sampled peaks: RSS 2006.8 MiB; process VRAM 1160.0 MiB
  warmup sampled peaks: RSS 2040.4 MiB; process VRAM 2184.0 MiB
  steady_state sampled peaks: RSS 2041.3 MiB; process VRAM 2184.0 MiB
Running k256_cuda-fp16; engine build may take several minutes
K=256 cuda-fp16: median 154.314 ms, 6.455 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.0973587/0.0133589; mask disagreement 0.000000%; max probability error 1.54213e-05
  placement: {'CUDAExecutionProvider': 1052, 'CPUExecutionProvider': 4}
  setup sampled peaks: RSS 1072.2 MiB; process VRAM 376.0 MiB
  first_forward sampled peaks: RSS 2018.5 MiB; process VRAM 2186.0 MiB
  validation sampled peaks: RSS 2038.8 MiB; process VRAM 2186.0 MiB
  warmup sampled peaks: RSS 2040.4 MiB; process VRAM 2186.0 MiB
  steady_state sampled peaks: RSS 2041.4 MiB; process VRAM 2186.0 MiB
Running k128_trt-fp16; engine build may take several minutes
K=128 trt-fp16: median 45.790 ms, 21.718 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.155533/0.0255741; mask disagreement 0.000000%; max probability error 6.57138e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 5403.8 MiB; process VRAM 1530.0 MiB
  first_forward sampled peaks: RSS 5240.3 MiB; process VRAM 1050.0 MiB
  validation sampled peaks: RSS 5242.8 MiB; process VRAM 1050.0 MiB
  warmup sampled peaks: RSS 5242.8 MiB; process VRAM 1050.0 MiB
  steady_state sampled peaks: RSS 5243.0 MiB; process VRAM 1050.0 MiB
Running k192_trt-fp16; engine build may take several minutes
K=192 trt-fp16: median 52.911 ms, 18.782 images/s; FP32 tolerance NOT MET
  max/mean logit error 11.9822/0.0625476; mask disagreement 0.000000%; max probability error 6.57138e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 3765.3 MiB; process VRAM 1032.0 MiB
  first_forward sampled peaks: RSS 3564.4 MiB; process VRAM 1058.0 MiB
  validation sampled peaks: RSS 3566.8 MiB; process VRAM 1058.0 MiB
  warmup sampled peaks: RSS 3566.8 MiB; process VRAM 1058.0 MiB
  steady_state sampled peaks: RSS 3567.1 MiB; process VRAM 1058.0 MiB
Running k256_trt-fp16; engine build may take several minutes
K=256 trt-fp16: median 60.486 ms, 16.422 images/s; FP32 tolerance NOT MET
  max/mean logit error 0.155533/0.0244041; mask disagreement 0.000000%; max probability error 6.57138e-05
  placement: {'TensorrtExecutionProvider': 1}
  setup sampled peaks: RSS 3771.4 MiB; process VRAM 1352.0 MiB
  first_forward sampled peaks: RSS 3567.9 MiB; process VRAM 1148.0 MiB
  validation sampled peaks: RSS 3570.3 MiB; process VRAM 1148.0 MiB
  warmup sampled peaks: RSS 3570.3 MiB; process VRAM 1148.0 MiB
  steady_state sampled peaks: RSS 3570.6 MiB; process VRAM 1148.0 MiB

K    Mode          Median ms  Images/s  RSS setup/first/steady MiB  VRAM setup/first/steady MiB  FP32 tolerance
128  cuda-fp32       220.390     4.529        1237.6/1767.6/1854.0          638.0/2184.0/4232.0  PASS
192  cuda-fp32       249.579     4.003        1241.5/1766.0/1852.5          632.0/2178.0/4226.0  PASS
256  cuda-fp32       282.702     3.523        1241.5/1765.9/1852.4          390.0/2192.0/4240.0  PASS
128  trt-fp32        101.403     9.830        2576.1/2320.5/2325.3         1158.0/1200.0/1200.0  PASS
192  trt-fp32        117.128     8.530        2576.1/2320.5/2325.4         1190.0/1232.0/1232.0  PASS
256  trt-fp32        134.358     7.416        2576.2/2320.7/2325.9         1352.0/1394.0/1394.0  PASS
128  trt-mixed        50.349    19.722        2552.4/2347.9/2350.9            602.0/644.0/644.0  NOT MET
192  trt-mixed        57.629    17.217        4217.8/3999.4/4002.1         1128.0/1028.0/1028.0  NOT MET
256  trt-mixed        65.114    15.300        4250.1/3999.4/4002.1         1352.0/1126.0/1126.0  NOT MET
128  cuda-fp16       118.228     8.417        1079.5/2024.1/2077.3          374.0/1160.0/2184.0  NOT MET
192  cuda-fp16       136.257     7.310        1079.2/1986.5/2041.3          374.0/1160.0/2184.0  NOT MET
256  cuda-fp16       154.314     6.455        1072.2/2018.5/2041.4          376.0/2186.0/2186.0  NOT MET
128  trt-fp16         45.790    21.718        5403.8/5240.3/5243.0         1530.0/1050.0/1050.0  NOT MET
192  trt-fp16         52.911    18.782        3765.3/3564.4/3567.1         1032.0/1058.0/1058.0  NOT MET
256  trt-fp16         60.486    16.422        3771.4/3567.9/3570.6         1352.0/1148.0/1148.0  NOT MET
```

## DIS5K Unaugmented

### K=192 (default)

Epoch 71 (TE1):
```
mIoU:     0.68594396
mIoU@0.5: 0.69081514
S-measure: 0.82805762
F-measure (adaptive/mean/max): 0.77097618 / 0.78066618 / 0.78795004
Weighted F-measure: 0.74021628
E-measure (adaptive/mean/max): 0.86982241 / 0.86936443 / 0.87292699
MAE:      0.05737433
HCE:      147.9
```

Epoch 71 (TE2):
```
mIoU:     0.75445138
mIoU@0.5: 0.75923887
S-measure: 0.86189121
F-measure (adaptive/mean/max): 0.84082008 / 0.84274607 / 0.84988012
Weighted F-measure: 0.80827064
E-measure (adaptive/mean/max): 0.91201443 / 0.90901557 / 0.91273479
MAE:      0.05009042
HCE:      337.2
```

Epoch 71 (TE3):
```
mIoU:     0.79656052
mIoU@0.5: 0.80250953
S-measure: 0.88600822
F-measure (adaptive/mean/max): 0.87890680 / 0.87965053 / 0.88781293
Weighted F-measure: 0.85177997
E-measure (adaptive/mean/max): 0.94272004 / 0.93879928 / 0.94326147
MAE:      0.03944475
HCE:      706.0
```

Epoch 71 (TE4):
```
mIoU:     0.76352957
mIoU@0.5: 0.77231575
S-measure: 0.86737758
F-measure (adaptive/mean/max): 0.86218998 / 0.86209305 / 0.87227991
Weighted F-measure: 0.83428531
E-measure (adaptive/mean/max): 0.93369862 / 0.92770544 / 0.93405388
MAE:      0.04882871
HCE:      2904.4
```

Epoch 71 (TE1-4):
```
mIoU:     0.75012135
mIoU@0.5: 0.75621981
S-measure: 0.86083366
F-measure (adaptive/mean/max): 0.83822325 / 0.84128896 / 0.84945876
Weighted F-measure: 0.80863805
E-measure (adaptive/mean/max): 0.91456387 / 0.91122118 / 0.91561863
MAE:      0.04893455
HCE:      1023.9
```

Epoch 71 (VD):
```
mIoU:     0.75453583
mIoU@0.5: 0.76063742
S-measure: 0.86138903
F-measure (adaptive/mean/max): 0.83615748 / 0.83909572 / 0.84733190
Weighted F-measure: 0.80941348
E-measure (adaptive/mean/max): 0.91802137 / 0.91479798 / 0.91911935
MAE:      0.04872611
HCE:      1076.6
```

Stats:
```
epoch=071 train_final_bce=0.0210 train_final_iou=0.0569 train_final_ssim=0.2203 train_localized_bce=0.1147 train_localized_ssim=0.2257 train_refinement_loss=0.2275 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2282 train_final_global_loss=0.1045 train_final_loss=0.2183 train_refinement_region_fraction=0.1669 train_ssim_region_fraction=0.2519 train_gate64_mean=0.7107 train_gate128_mean=0.5775 train_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.800 boundary=0.4570 utility=2.4111 boundary_weight=0.200 utility_weight=0.800 boundary_contribution=0.0229 utility_contribution=0.4822 sampled_rho=0.2475 exploration=128.0 sampled_positive_capture=0.8643
epoch=071 eval_loss=2.7053 eval_iou=0.7703 eval_dice=0.8703 eval_gate64_mean=0.6851 eval_gate128_mean=0.5420 eval_gate256_mean=1.0000 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.5357, 0.0707, 0.0026)  128=(0.9294, 0.2307, 0.0088)  256=(0.0000, 0.0000, 0.0000)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.5993, 0.1075, 0.0075)  128=(0.9814, 0.3155, 0.0200)  256=(0.0000, 0.0000, 0.0000)
IoU32: 0.6229  IoU64: 0.6967  IoU128: 0.7397  IoU256: 0.7662  IoUfinal: 0.7703
Recovery 32->64: 0.3818  64->128: 0.3366  128->256: 0.2460  256->final: 0.0620
```

DIS-VD K Sweep:

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74688996 | 0.75170890 | 0.85593542 | 0.82922764 | 0.83159341 | 0.84038489 | 0.80245611 | 0.91582581 | 0.91304702 | 0.91716338 | 0.04997171 | 1352.6 |         598.97 |
|   48 |         4.69% | 0.75012474 | 0.75542968 | 0.85794923 | 0.83219500 | 0.83504818 | 0.84370465 | 0.80565700 | 0.91689737 | 0.91375915 | 0.91790295 | 0.04950387 | 1263.4 |         599.64 |
|   64 |         6.25% | 0.75089101 | 0.75634118 | 0.85850547 | 0.83285770 | 0.83576838 | 0.84436167 | 0.80632633 | 0.91710117 | 0.91391784 | 0.91808561 | 0.04938399 | 1234.0 |         599.55 |
|   80 |         7.81% | 0.75159652 | 0.75716372 | 0.85904237 | 0.83343586 | 0.83642264 | 0.84494188 | 0.80694442 | 0.91726535 | 0.91408270 | 0.91826822 | 0.04925888 | 1207.7 |         599.36 |
|   96 |         9.38% | 0.75218193 | 0.75785386 | 0.85955114 | 0.83398044 | 0.83697354 | 0.84543093 | 0.80745973 | 0.91738867 | 0.91422499 | 0.91842869 | 0.04916687 | 1184.0 |         598.41 |
|  112 |        10.94% | 0.75269373 | 0.75846337 | 0.85995107 | 0.83443514 | 0.83744172 | 0.84585883 | 0.80789371 | 0.91752064 | 0.91434995 | 0.91857185 | 0.04907704 | 1161.5 |         599.99 |
|  128 |        12.50% | 0.75315424 | 0.75900585 | 0.86032345 | 0.83484498 | 0.83785355 | 0.84622729 | 0.80827739 | 0.91764951 | 0.91447191 | 0.91871737 | 0.04899631 | 1143.2 |         599.17 |
|  160 |        15.62% | 0.75393625 | 0.75992539 | 0.86094772 | 0.83556525 | 0.83854707 | 0.84685330 | 0.80892037 | 0.91784105 | 0.91463454 | 0.91892179 | 0.04885022 | 1107.3 |         598.93 |
|  192 |        18.75% | 0.75453581 | 0.76063741 | 0.86138902 | 0.83615749 | 0.83909574 | 0.84733191 | 0.80941348 | 0.91802138 | 0.91479799 | 0.91911938 | 0.04872610 | 1076.6 |         597.94 |
|  384 |        37.50% | 0.75624518 | 0.76269629 | 0.86270749 | 0.83788786 | 0.84066378 | 0.84876427 | 0.81078796 | 0.91855867 | 0.91521573 | 0.91965140 | 0.04831318 |  976.3 |         599.38 |
| 1024 |       100.00% | 0.75668997 | 0.76322849 | 0.86307523 | 0.83834228 | 0.84108282 | 0.84913525 | 0.81114479 | 0.91872014 | 0.91534923 | 0.91981576 | 0.04817537 |  950.1 |         597.31 |

DIS-TE1-4 K Sweep:

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74318295 | 0.74796995 | 0.85565435 | 0.83243226 | 0.83503974 | 0.84354429 | 0.80270944 | 0.91344553 | 0.91005735 | 0.91400051 | 0.04995120 | 1222.8 |        3366.97 |
|   48 |         4.69% | 0.74610872 | 0.75141683 | 0.85774266 | 0.83491046 | 0.83793953 | 0.84633357 | 0.80541058 | 0.91383716 | 0.91050296 | 0.91464463 | 0.04957497 | 1158.6 |        3405.89 |
|   64 |         6.25% | 0.74677631 | 0.75221326 | 0.85823930 | 0.83546370 | 0.83852417 | 0.84687617 | 0.80597024 | 0.91395631 | 0.91061735 | 0.91480126 | 0.04947467 | 1140.0 |        3269.43 |
|   80 |         7.81% | 0.74739823 | 0.75295517 | 0.85869106 | 0.83594437 | 0.83904818 | 0.84735723 | 0.80647877 | 0.91405523 | 0.91072614 | 0.91495250 | 0.04938477 | 1121.1 |        3060.06 |
|   96 |         9.38% | 0.74792415 | 0.75358487 | 0.85910231 | 0.83636814 | 0.83948865 | 0.84777097 | 0.80690676 | 0.91414449 | 0.91082624 | 0.91508775 | 0.04930385 | 1103.6 |        3224.27 |
|  112 |        10.94% | 0.74842490 | 0.75418252 | 0.85947832 | 0.83676020 | 0.83989600 | 0.84815736 | 0.80730596 | 0.91421505 | 0.91091754 | 0.91520872 | 0.04923104 | 1087.8 |        2945.46 |
|  128 |        12.50% | 0.74882563 | 0.75466361 | 0.85979603 | 0.83710700 | 0.84022717 | 0.84846256 | 0.80762644 | 0.91429866 | 0.91099261 | 0.91530914 | 0.04916412 | 1073.2 |        3316.10 |
|  160 |        15.62% | 0.74954318 | 0.75552365 | 0.86036345 | 0.83772070 | 0.84081800 | 0.84901775 | 0.80818863 | 0.91443870 | 0.91111481 | 0.91547393 | 0.04904044 | 1045.9 |        2975.34 |
|  192 |        18.75% | 0.75012130 | 0.75621977 | 0.86083363 | 0.83822323 | 0.84128891 | 0.84945870 | 0.80863800 | 0.91456386 | 0.91122117 | 0.91561862 | 0.04893456 | 1023.9 |        2662.68 |
|  384 |        37.50% | 0.75184980 | 0.75830418 | 0.86227634 | 0.83981986 | 0.84274355 | 0.85080310 | 0.81001253 | 0.91500735 | 0.91160272 | 0.91612835 | 0.04856618 |  946.6 |        2657.38 |
| 1024 |       100.00% | 0.75239055 | 0.75895922 | 0.86272615 | 0.84032079 | 0.84320120 | 0.85123007 | 0.81044154 | 0.91515453 | 0.91174489 | 0.91631468 | 0.04842860 |  916.9 |        2664.13 |

#### Recurrent (untrained)

Resolutions: \[1024, 4096\]; refine fraction: 0.1875

VD:
```
mIoU:     0.76329391
mIoU@0.5: 0.76426680
S-measure: 0.86116220
F-measure (adaptive/mean/max): 0.84716463 / 0.84577251 / 0.84982641
Weighted F-measure: 0.81640865
E-measure (adaptive/mean/max): 0.91991129 / 0.91661058 / 0.91947613
MAE:      0.04723400
HCE:      1014.3
```

TE1
```
mIoU:     0.69171511
mIoU@0.5: 0.69242592
S-measure: 0.82709191
F-measure (adaptive/mean/max): 0.78487743 / 0.78552010 / 0.78921863
Weighted F-measure: 0.74510107
E-measure (adaptive/mean/max): 0.87289154 / 0.87033196 / 0.87288686
MAE:      0.05682398
HCE:      146.2
```

TE2
```
mIoU:     0.76053526
mIoU@0.5: 0.76120059
S-measure: 0.86106316
F-measure (adaptive/mean/max): 0.84898461 / 0.84752089 / 0.85122058
Weighted F-measure: 0.81312776
E-measure (adaptive/mean/max): 0.91333176 / 0.91030271 / 0.91306222
MAE:      0.04919322
HCE:      331.1
```

TE3
```
mIoU:     0.80421366
mIoU@0.5: 0.80508445
S-measure: 0.88509743
F-measure (adaptive/mean/max): 0.88749683 / 0.88573932 / 0.88977507
Weighted F-measure: 0.85805774
E-measure (adaptive/mean/max): 0.94400184 / 0.94030432 / 0.94364206
MAE:      0.03817155
HCE:      702.2
```

TE4
```
mIoU:     0.77778420
mIoU@0.5: 0.77941407
S-measure: 0.86813329
F-measure (adaptive/mean/max): 0.87476223 / 0.87276632 / 0.87721286
Weighted F-measure: 0.84569330
E-measure (adaptive/mean/max): 0.93462102 / 0.93057447 / 0.93446730
MAE:      0.04615145
HCE:      2826.2
```

TE1-4
```
mIoU:     0.75856206
mIoU@0.5: 0.75953127
S-measure: 0.86034645
F-measure (adaptive/mean/max): 0.84903027 / 0.84788666 / 0.85183811
Weighted F-measure: 0.81549497
E-measure (adaptive/mean/max): 0.91621156 / 0.91287836 / 0.91596000
MAE:      0.04758505
HCE:      1001.4
```

#### Dynamic K

##### Dynamic K: edges

TE1:
```
mIoU:     0.68625846
mIoU@0.5: 0.69117771
S-measure: 0.82837940
F-measure (adaptive/mean/max): 0.77151419 / 0.78110287 / 0.78825776
Weighted F-measure: 0.74053655
E-measure (adaptive/mean/max): 0.87007930 / 0.86954104 / 0.87309366
MAE:      0.05729147
HCE:      141.8

Mode: edges
FLOPs mean:   404,488,950,394.88
FLOPs median: 399,413,706,752.00
FLOPs mode:   424,749,596,672 / 439,344,515,072
FLOPs min:    280,349,898,752
FLOPs max:    750,420,365,312
```

TE2:
```
mIoU:     0.75503276
mIoU@0.5: 0.75992619
S-measure: 0.86235285
F-measure (adaptive/mean/max): 0.84173234 / 0.84351092 / 0.85038773
Weighted F-measure: 0.80880172
E-measure (adaptive/mean/max): 0.91225503 / 0.90919461 / 0.91294598
MAE:      0.04991269
HCE:      318.9

Mode: edges
FLOPs mean:   442,343,548,559.36
FLOPs median: 435,503,747,072.00
FLOPs mode:   415,544,932,352 / 390,195,863,552
FLOPs min:    295,712,970,752
FLOPs max:    822,626,803,712
```

TE3:
```
mIoU:     0.79828970
mIoU@0.5: 0.80453376
S-measure: 0.88724319
F-measure (adaptive/mean/max): 0.88084510 / 0.88129502 / 0.88912998
Weighted F-measure: 0.85315416
E-measure (adaptive/mean/max): 0.94337888 / 0.93913214 / 0.94374220
MAE:      0.03906298
HCE:      637.9

Mode: edges
FLOPs mean:   467,226,201,313.28
FLOPs median: 456,243,894,272.00
FLOPs mode:   473,143,273,472 / 422,445,135,872 / 514,623,567,872
FLOPs min:    297,249,277,952
FLOPs max:    807,263,731,712
```

TE4:
```
mIoU:     0.76961191
mIoU@0.5: 0.77967156
S-measure: 0.87229953
F-measure (adaptive/mean/max): 0.86736049 / 0.86698090 / 0.87730578
Weighted F-measure: 0.83909228
E-measure (adaptive/mean/max): 0.93518806 / 0.92900594 / 0.93583976
MAE:      0.04747180
HCE:      2550.7

Mode: edges
FLOPs mean:   523,573,020,508.16
FLOPs median: 510,398,723,072.00
FLOPs mode:   500,796,803,072 / 487,738,191,872 / 440,112,668,672
FLOPs min:    334,888,804,352
FLOPs max:    883,297,759,232
```

TE1-4:
```
mIoU:     0.75229821
mIoU@0.5: 0.75882731
S-measure: 0.86256874
F-measure (adaptive/mean/max): 0.84036303 / 0.84322243 / 0.85121904
Weighted F-measure: 0.81039617
E-measure (adaptive/mean/max): 0.91522532 / 0.91171843 / 0.91628101
MAE:      0.04843473
HCE:      912.3

Mode: edges
FLOPs mean:   459,407,930,193.92
FLOPs median: 447,026,051,072.00
FLOPs mode:   439,344,515,072 / 432,431,132,672
FLOPs min:    280,349,898,752
FLOPs max:    883,297,759,232
```

VD:
```
mIoU:     0.75655177
mIoU@0.5: 0.76307331
S-measure: 0.86296987
F-measure (adaptive/mean/max): 0.83829465 / 0.84097469 / 0.84900487
Weighted F-measure: 0.81099180
E-measure (adaptive/mean/max): 0.91864606 / 0.91522505 / 0.91967464
MAE:      0.04818240
HCE:      949.7

Mode: edges
FLOPs mean:   464,346,801,086.64
FLOPs median: 452,787,203,072.00
FLOPs mode:   416,313,085,952
FLOPs min:    288,031,434,752
FLOPs max:    900,197,138,432
```

##### Dynamic K: positive (area)

TE1:
```
mIoU:     0.68626220
mIoU@0.5: 0.69118160
S-measure: 0.82838189
F-measure (adaptive/mean/max): 0.77151872 / 0.78110828 / 0.78826401
Weighted F-measure: 0.74054196
E-measure (adaptive/mean/max): 0.87008124 / 0.86954298 / 0.87309577
MAE:      0.05729095
HCE:      141.8

Mode: positive
FLOPs mean:   452,716,913,192.96
FLOPs median: 438,192,284,672.00
FLOPs mode:   410,167,857,152
FLOPs min:    280,349,898,752
FLOPs max:    917,096,517,632
```

TE2:
```
mIoU:     0.75502480
mIoU@0.5: 0.75991843
S-measure: 0.86234942
F-measure (adaptive/mean/max): 0.84173120 / 0.84350990 / 0.85038711
Weighted F-measure: 0.80879821
E-measure (adaptive/mean/max): 0.91225743 / 0.90919704 / 0.91294839
MAE:      0.04991210
HCE:      319.0

Mode: positive
FLOPs mean:   500,005,367,644.16
FLOPs median: 487,738,191,872.00
FLOPs mode:   503,101,263,872
FLOPs min:    295,712,970,752
FLOPs max:    849,512,179,712
```

TE3:
```
mIoU:     0.79828638
mIoU@0.5: 0.80453082
S-measure: 0.88724209
F-measure (adaptive/mean/max): 0.88084462 / 0.88129479 / 0.88913007
Weighted F-measure: 0.85315299
E-measure (adaptive/mean/max): 0.94337772 / 0.93913086 / 0.94374116
MAE:      0.03906364
HCE:      638.1

Mode: positive
FLOPs mean:   520,877,223,096.32
FLOPs median: 507,710,185,472.00
FLOPs mode:   516,159,875,072 / 510,782,799,872 / 507,710,185,472
FLOPs min:    297,249,277,952
FLOPs max:    874,848,069,632
```

TE4:
```
mIoU:     0.76961195
mIoU@0.5: 0.77967320
S-measure: 0.87230388
F-measure (adaptive/mean/max): 0.86736639 / 0.86698635 / 0.87731243
Weighted F-measure: 0.83909541
E-measure (adaptive/mean/max): 0.93518888 / 0.92900585 / 0.93584056
MAE:      0.04747118
HCE:      2550.5

Mode: positive
FLOPs mean:   563,834,300,395.52
FLOPs median: 553,415,324,672.00
FLOPs mode:   532,291,100,672
FLOPs min:    334,888,804,352
FLOPs max:    933,995,896,832
```

TE1-4:
```
mIoU:     0.75229633
mIoU@0.5: 0.75882601
S-measure: 0.86256932
F-measure (adaptive/mean/max): 0.84036523 / 0.84322483 / 0.85122210
Weighted F-measure: 0.81039714
E-measure (adaptive/mean/max): 0.91522632 / 0.91171918 / 0.91628199
MAE:      0.04843447
HCE:      912.4

Mode: positive
FLOPs mean:   509,358,451,082.24
FLOPs median: 495,803,804,672.00
FLOPs mode:   510,782,799,872
FLOPs min:    280,349,898,752
FLOPs max:    933,995,896,832
```

VD:
```
mIoU:     0.75656695
mIoU@0.5: 0.76308912
S-measure: 0.86297835
F-measure (adaptive/mean/max): 0.83831074 / 0.84099360 / 0.84902642
Weighted F-measure: 0.81101096
E-measure (adaptive/mean/max): 0.91865347 / 0.91523182 / 0.91968191
MAE:      0.04817980
HCE:      949.7

Mode: positive
FLOPs mean:   519,756,681,433.87
FLOPs median: 513,855,414,272.00
FLOPs mode:   610,629,588,992 / 421,676,982,272
FLOPs min:    288,031,434,752
FLOPs max:    905,574,213,632
```

##### Dynamic K: recurrent, edges

TE1:
```
mIoU:     0.69194628
mIoU@0.5: 0.69265277
S-measure: 0.82737420
F-measure (adaptive/mean/max): 0.78535213 / 0.78583638 / 0.78942952
Weighted F-measure: 0.74532888
E-measure (adaptive/mean/max): 0.87304338 / 0.87040781 / 0.87294848
MAE:      0.05678648
HCE:      141.2

Mode: edges
FLOPs mean:   1,097,417,469,931.52
FLOPs median: 1,065,861,266,432.00
FLOPs mode:   1,190,624,059,392
FLOPs min:    323,722,606,592
FLOPs max:    3,864,637,509,632
```

TE2:
```
mIoU:     0.76086981
mIoU@0.5: 0.76154578
S-measure: 0.86134800
F-measure (adaptive/mean/max): 0.84954063 / 0.84801940 / 0.85161279
Weighted F-measure: 0.81343742
E-measure (adaptive/mean/max): 0.91339709 / 0.91035102 / 0.91313340
MAE:      0.04909621
HCE:      317.2

Mode: edges
FLOPs mean:   1,385,791,730,851.84
FLOPs median: 1,309,564,168,192.00
FLOPs mode:   2,068,652,265,472
FLOPs min:    408,536,799,232
FLOPs max:    4,447,794,685,952
```

TE3:
```
mIoU:     0.80536347
mIoU@0.5: 0.80628057
S-measure: 0.88588508
F-measure (adaptive/mean/max): 0.88876135 / 0.88686058 / 0.89075574
Weighted F-measure: 0.85893635
E-measure (adaptive/mean/max): 0.94425894 / 0.94048281 / 0.94387433
MAE:      0.03789993
HCE:      647.7

Mode: edges
FLOPs mean:   1,660,341,691,699.20
FLOPs median: 1,521,984,397,312.00
FLOPs mode:   2,560,934,275,072
FLOPs min:    425,068,234,752
FLOPs max:    4,155,153,723,392
```

TE4:
```
mIoU:     0.78298975
mIoU@0.5: 0.78482350
S-measure: 0.87176916
F-measure (adaptive/mean/max): 0.87874030 / 0.87664103 / 0.88099934
Weighted F-measure: 0.84946987
E-measure (adaptive/mean/max): 0.93599195 / 0.93203090 / 0.93598283
MAE:      0.04500076
HCE:      2496.5

Mode: edges
FLOPs mean:   2,393,404,446,064.64
FLOPs median: 2,166,945,354,752.00
FLOPs mode:   2,307,517,816,832
FLOPs min:    724,538,324,992
FLOPs max:    6,952,386,527,232
```

TE1-4:
```
mIoU:     0.76029233
mIoU@0.5: 0.76132566
S-measure: 0.86159411
F-measure (adaptive/mean/max): 0.85059860 / 0.84933935 / 0.85317478
Weighted F-measure: 0.81679313
E-measure (adaptive/mean/max): 0.91667284 / 0.91331814 / 0.91644465
MAE:      0.04719585
HCE:      900.7

Mode: edges
FLOPs mean:   1,634,238,834,636.80
FLOPs median: 1,437,754,386,432.00
FLOPs mode:   1,190,624,059,392 / 1,086,218,995,712 / 1,033,563,277,312 / 1,574,530,537,472
FLOPs min:    323,722,606,592
FLOPs max:    6,952,386,527,232
```

VD:
```
mIoU:     0.76480568
mIoU@0.5: 0.76585295
S-measure: 0.86221956
F-measure (adaptive/mean/max): 0.84856771 / 0.84708265 / 0.85099055
Weighted F-measure: 0.81746473
E-measure (adaptive/mean/max): 0.92020402 / 0.91692411 / 0.91982888
MAE:      0.04682967
HCE:      915.9

Mode: edges
FLOPs mean:   1,682,659,178,190.98
FLOPs median: 1,516,965,404,672.00
FLOPs mode:   1,071,287,058,432
FLOPs min:    340,874,749,952
FLOPs max:    7,297,558,167,552
```

##### Dynamic K: recurrent, positive

TE1:
```
mIoU:     0.69193488
mIoU@0.5: 0.69264262
S-measure: 0.82737187
F-measure (adaptive/mean/max): 0.78544645 / 0.78593216 / 0.78953023
Weighted F-measure: 0.74540041
E-measure (adaptive/mean/max): 0.87309769 / 0.87046084 / 0.87300142
MAE:      0.05677675
HCE:      142.8

Mode: positive
FLOPs mean:   2,588,279,375,360.00
FLOPs median: 2,253,390,369,792.00
FLOPs mode:   2,576,457,336,832 / 2,430,126,323,712
FLOPs min:    326,090,258,432
FLOPs max:    10,326,899,904,512
```

TE2:
```
mIoU:     0.76080709
mIoU@0.5: 0.76148438
S-measure: 0.86133106
F-measure (adaptive/mean/max): 0.84960007 / 0.84808121 / 0.85167888
Weighted F-measure: 0.81346577
E-measure (adaptive/mean/max): 0.91343477 / 0.91038942 / 0.91317163
MAE:      0.04908727
HCE:      319.4

Mode: positive
FLOPs mean:   3,216,594,326,650.88
FLOPs median: 2,931,525,117,952.00
FLOPs mode:   1,016,211,699,712 / 3,316,404,785,152 / 2,759,892,764,672
FLOPs min:    458,152,169,472
FLOPs max:    9,042,342,520,832
```

TE3:
```
mIoU:     0.80529316
mIoU@0.5: 0.80621162
S-measure: 0.88584948
F-measure (adaptive/mean/max): 0.88878907 / 0.88688939 / 0.89078703
Weighted F-measure: 0.85894318
E-measure (adaptive/mean/max): 0.94424741 / 0.94047016 / 0.94386550
MAE:      0.03791403
HCE:      651.6

Mode: positive
FLOPs mean:   3,438,044,175,380.48
FLOPs median: 3,239,672,338,432.00
FLOPs mode:   1,923,912,230,912 / 1,509,061,087,232 / 2,697,165,453,312
FLOPs min:    425,068,234,752
FLOPs max:    9,034,531,284,992
```

TE4:
```
mIoU:     0.78294329
mIoU@0.5: 0.78478000
S-measure: 0.87176946
F-measure (adaptive/mean/max): 0.87878350 / 0.87668517 / 0.88104684
Weighted F-measure: 0.84949807
E-measure (adaptive/mean/max): 0.93598057 / 0.93201693 / 0.93597513
MAE:      0.04501172
HCE:      2500.9

Mode: positive
FLOPs mean:   3,946,172,231,249.92
FLOPs median: 3,722,188,849,152.00
FLOPs mode:   5,188,422,172,672 / 6,336,296,179,712 / 2,385,392,361,472
FLOPs min:    773,469,796,352
FLOPs max:    10,401,412,145,152
```

TE1-4:
```
mIoU:     0.76024461
mIoU@0.5: 0.76127965
S-measure: 0.86158047
F-measure (adaptive/mean/max): 0.85065477 / 0.84939698 / 0.85323599
Weighted F-measure: 0.81682686
E-measure (adaptive/mean/max): 0.91669011 / 0.91333434 / 0.91646347
MAE:      0.04719744
HCE:      903.7

Mode: positive
FLOPs mean:   3,297,272,527,160.32
FLOPs median: 3,047,782,961,152.00
FLOPs mode:   3,527,504,945,152 / 2,576,457,336,832 / 3,028,194,373,632 / 2,819,084,060,672 / 1,740,428,132,352
FLOPs min:    326,090,258,432
FLOPs max:    10,401,412,145,152
```

VD:
```
mIoU:     0.76485465
mIoU@0.5: 0.76590321
S-measure: 0.86225301
F-measure (adaptive/mean/max): 0.84870963 / 0.84722824 / 0.85114583
Weighted F-measure: 0.81759566
E-measure (adaptive/mean/max): 0.92023462 / 0.91695303 / 0.91985909
MAE:      0.04680913
HCE:      917.4

Mode: positive
FLOPs mean:   3,466,422,997,209.87
FLOPs median: 3,231,785,096,192.00
FLOPs mode:   1,294,058,309,632 / 5,821,512,015,872 / 2,083,123,484,672
FLOPs min:    340,874,749,952
FLOPs max:    9,388,836,513,792
```

## DIS5K Augmented

### K=192 (default)

Epoch 8 (TE1):
```
mIoU:     0.69075378
mIoU@0.5: 0.69576587
S-measure: 0.83041735
F-measure (adaptive/mean/max): 0.77038101 / 0.78070389 / 0.78922004
Weighted F-measure: 0.74198403
E-measure (adaptive/mean/max): 0.86899966 / 0.87009233 / 0.87424389
MAE:      0.05736642
HCE:      125.3
```

Epoch 8 (TE2):
```
mIoU:     0.76085086
mIoU@0.5: 0.76581776
S-measure: 0.86228268
F-measure (adaptive/mean/max): 0.83657121 / 0.83917352 / 0.84744691
Weighted F-measure: 0.80840345
E-measure (adaptive/mean/max): 0.90980554 / 0.90782229 / 0.91175572
MAE:      0.05131859
HCE:      294.6
```

Epoch 8 (TE3):
```
mIoU:     0.79526685
mIoU@0.5: 0.80145078
S-measure: 0.88424605
F-measure (adaptive/mean/max): 0.87184815 / 0.87317553 / 0.88260007
Weighted F-measure: 0.84669502
E-measure (adaptive/mean/max): 0.93819891 / 0.93571278 / 0.94012109
MAE:      0.04077175
HCE:      639.2
```

Epoch 8 (TE4):
```
mIoU:     0.76522398
mIoU@0.5: 0.77423676
S-measure: 0.86907727
F-measure (adaptive/mean/max): 0.85581040 / 0.85575385 / 0.86720726
Weighted F-measure: 0.83072955
E-measure (adaptive/mean/max): 0.93042376 / 0.92623346 / 0.93181545
MAE:      0.04878393
HCE:      2799.4
```

Epoch 8 (TE1-4)
```
mIoU:     0.75302388
mIoU@0.5: 0.75931782
S-measure: 0.86150587
F-measure (adaptive/mean/max): 0.83365265 / 0.83720169 / 0.84658782
Weighted F-measure: 0.80695301
E-measure (adaptive/mean/max): 0.91185695 / 0.90996521 / 0.91432459
MAE:      0.04956018
HCE:      964.6
```

Epoch 8 (VD):
```
mIoU:     0.75960047
mIoU@0.5: 0.76600509
S-measure: 0.86471878
F-measure (adaptive/mean/max): 0.83384219 / 0.83723703 / 0.84668712
Weighted F-measure: 0.81002444
E-measure (adaptive/mean/max): 0.91644362 / 0.91422893 / 0.91879764
MAE:      0.04806585
HCE:      1030.1
```

Stats:
```
epoch=008 train_final_bce=0.0245 train_final_iou=0.0592 train_final_ssim=0.2198 train_localized_bce=0.1203 train_localized_ssim=0.2215 train_refinement_loss=0.2310 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.2326 train_final_global_loss=0.1091 train_final_loss=0.2246 train_refinement_region_fraction=0.1799 train_ssim_region_fraction=0.2910 train_gate64_mean=0.6865 train_gate128_mean=0.7211 train_gate256_mean=0.8851 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.000 boundary=0.0661 utility=3.1372 boundary_weight=1.000 utility_weight=0.000 boundary_contribution=0.0165 utility_contribution=0.0000 sampled_rho=0.0839 exploration=128.0 sampled_positive_capture=0.7352
epoch=008 eval_loss=2.5490 eval_iou=0.7707 eval_dice=0.8705 eval_gate64_mean=0.6887 eval_gate128_mean=0.7123 eval_gate256_mean=0.8731 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4400, 0.2228, 0.0703)  128=(0.4938, 0.0838, 0.0077)  256=(0.1753, 0.0708, 0.0319)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.4297, 0.2410, 0.0791)  128=(0.4477, 0.1244, 0.0080)  256=(0.1902, 0.0845, 0.0373)
IoU32: 0.6307  IoU64: 0.7011  IoU128: 0.7365  IoU256: 0.7677  IoUfinal: 0.7707
Recovery 32->64: 0.3584  64->128: 0.3084  128->256: 0.2436  256->final: 0.0371
epoch=008 saved new best checkpoint
```

DIS-TE1-4 K Sweep

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74862025 | 0.75398060 | 0.85779139 | 0.82907594 | 0.83222051 | 0.84199218 | 0.80259899 | 0.91091900 | 0.90877392 | 0.91298611 | 0.05029080 | 1110.0 |        2704.30 |
|   48 |         4.69% | 0.74997526 | 0.75559183 | 0.85896013 | 0.83037797 | 0.83385388 | 0.84366726 | 0.80409171 | 0.91109673 | 0.90930932 | 0.91358146 | 0.05008532 | 1080.1 |        3187.44 |
|   64 |         6.25% | 0.75040382 | 0.75611606 | 0.85934193 | 0.83080881 | 0.83434872 | 0.84414082 | 0.80451804 | 0.91117572 | 0.90940075 | 0.91368754 | 0.05001613 | 1066.1 |        2759.68 |
|   80 |         7.81% | 0.75084072 | 0.75664599 | 0.85967564 | 0.83122133 | 0.83482812 | 0.84458798 | 0.80493318 | 0.91125171 | 0.90949611 | 0.91379752 | 0.04994936 | 1052.6 |        2719.51 |
|   96 |         9.38% | 0.75124317 | 0.75713798 | 0.85999199 | 0.83164178 | 0.83526372 | 0.84497152 | 0.80530631 | 0.91135107 | 0.90957391 | 0.91388366 | 0.04988700 | 1038.9 |        2668.78 |
|  112 |        10.94% | 0.75161715 | 0.75759284 | 0.86028673 | 0.83201017 | 0.83566160 | 0.84531691 | 0.80565311 | 0.91143226 | 0.90964645 | 0.91396710 | 0.04982560 | 1025.1 |        2645.29 |
|  128 |        12.50% | 0.75195971 | 0.75801014 | 0.86055533 | 0.83237236 | 0.83601749 | 0.84562051 | 0.80596494 | 0.91150931 | 0.90970856 | 0.91403943 | 0.04977131 | 1012.5 |        2642.98 |
|  160 |        15.62% | 0.75252569 | 0.75870648 | 0.86106617 | 0.83304344 | 0.83664576 | 0.84614034 | 0.80648900 | 0.91169333 | 0.90984477 | 0.91419175 | 0.04966147 |  988.3 |        2642.03 |
|  192 |        18.75% | 0.75302386 | 0.75931779 | 0.86150587 | 0.83365265 | 0.83720168 | 0.84658779 | 0.80695300 | 0.91185695 | 0.90996521 | 0.91432459 | 0.04956018 |  964.6 |        2644.45 |
|  384 |        37.50% | 0.75490884 | 0.76163859 | 0.86319217 | 0.83594964 | 0.83920706 | 0.84813158 | 0.80865649 | 0.91249680 | 0.91044472 | 0.91487145 | 0.04915534 |  867.1 |        2645.08 |
| 1024 |       100.00% | 0.75559954 | 0.76250781 | 0.86382024 | 0.83680057 | 0.83993343 | 0.84869060 | 0.80926852 | 0.91270407 | 0.91058762 | 0.91505347 | 0.04898062 |  813.6 |        2645.60 |

#### Dynamic K

##### Dynamic K: edges

TE1:
```
mIoU:     0.69115370
mIoU@0.5: 0.69622458
S-measure: 0.83088824
F-measure (adaptive/mean/max): 0.77155836 / 0.78149304 / 0.78954778
Weighted F-measure: 0.74254146
E-measure (adaptive/mean/max): 0.86940968 / 0.87028999 / 0.87432713
MAE:      0.05728489
HCE:      118.5

Mode: edges
FLOPs mean:   403,603,097,743.36
FLOPs median: 398,645,553,152.00
FLOPs mode:   377,137,252,352 / 417,081,239,552
FLOPs min:    260,504,881,152
FLOPs max:    739,666,214,912
```

TE2:
```
mIoU:     0.76180856
mIoU@0.5: 0.76695667
S-measure: 0.86313169
F-measure (adaptive/mean/max): 0.83836957 / 0.84065952 / 0.84834717
Weighted F-measure: 0.80946264
E-measure (adaptive/mean/max): 0.91035724 / 0.90820936 / 0.91208394
MAE:      0.05103906
HCE:      267.9

Mode: edges
FLOPs mean:   440,936,528,384.00
FLOPs median: 435,119,670,272.00
FLOPs mode:   380,209,866,752 / 432,431,132,672
FLOPs min:    299,553,738,752
FLOPs max:    821,090,496,512
```

TE3:
```
mIoU:     0.79735773
mIoU@0.5: 0.80393606
S-measure: 0.88578907
F-measure (adaptive/mean/max): 0.87492615 / 0.87570113 / 0.88428556
Weighted F-measure: 0.84860977
E-measure (adaptive/mean/max): 0.93929792 / 0.93635462 / 0.94082273
MAE:      0.04031133
HCE:      536.8

Mode: edges
FLOPs mean:   467,619,575,029.76
FLOPs median: 457,780,201,472.00
FLOPs mode:   380,209,866,752 / 453,171,279,872 / 430,126,671,872
FLOPs min:    303,394,506,752
FLOPs max:    775,001,280,512
```

TE4:
```
mIoU:     0.77167546
mIoU@0.5: 0.78229791
S-measure: 0.87452189
F-measure (adaptive/mean/max): 0.86259996 / 0.86185754 / 0.87284399
Weighted F-measure: 0.83619154
E-measure (adaptive/mean/max): 0.93227813 / 0.92746294 / 0.93363311
MAE:      0.04733000
HCE:      2308.2

Mode: edges
FLOPs mean:   521,614,545,121.28
FLOPs median: 503,869,417,472.00
FLOPs mode:   503,869,417,472
FLOPs min:    294,944,817,152
FLOPs max:    901,733,445,632
```

TE1-4:
```
mIoU:     0.75549886
mIoU@0.5: 0.76235381
S-measure: 0.86358272
F-measure (adaptive/mean/max): 0.83686351 / 0.83992781 / 0.84864812
Weighted F-measure: 0.80920135
E-measure (adaptive/mean/max): 0.91283574 / 0.91057923 / 0.91501417
MAE:      0.04899132
HCE:      807.8

Mode: edges
FLOPs mean:   458,443,436,569.60
FLOPs median: 445,489,743,872.00
FLOPs mode:   430,126,671,872
FLOPs min:    260,504,881,152
FLOPs max:    901,733,445,632
```

VD:
```
mIoU:     0.76196303
mIoU@0.5: 0.76887936
S-measure: 0.86687694
F-measure (adaptive/mean/max): 0.83708550 / 0.84003741 / 0.84878925
Weighted F-measure: 0.81221905
E-measure (adaptive/mean/max): 0.91755262 / 0.91492083 / 0.91951592
MAE:      0.04740660
HCE:      856.6

Mode: edges
FLOPs mean:   463,089,830,846.64
FLOPs median: 453,555,356,672.00
FLOPs mode:   428,590,364,672 / 403,254,474,752
FLOPs min:    299,553,738,752
FLOPs max:    899,428,984,832
```

##### Dynamic K: positive

TE1:
```
mIoU:     0.69114592
mIoU@0.5: 0.69621728
S-measure: 0.83089487
F-measure (adaptive/mean/max): 0.77156824 / 0.78150272 / 0.78955858
Weighted F-measure: 0.74254552
E-measure (adaptive/mean/max): 0.86940988 / 0.87029018 / 0.87432730
MAE:      0.05728496
HCE:      118.6

Mode: positive
FLOPs mean:   452,860,096,430.08
FLOPs median: 435,119,670,272.00
FLOPs mode:   331,048,036,352 / 443,953,436,672 / 372,528,330,752
FLOPs min:    260,504,881,152
FLOPs max:    918,632,824,832
```

TE2:
```
mIoU:     0.76182514
mIoU@0.5: 0.76697399
S-measure: 0.86314128
F-measure (adaptive/mean/max): 0.83839573 / 0.84068574 / 0.84837500
Weighted F-measure: 0.80948831
E-measure (adaptive/mean/max): 0.91037309 / 0.90822574 / 0.91210090
MAE:      0.05103350
HCE:      268.0

Mode: positive
FLOPs mean:   502,371,201,658.88
FLOPs median: 492,731,190,272.00
FLOPs mode:   440,112,668,672 / 407,863,396,352 / 447,026,051,072
FLOPs min:    299,553,738,752
FLOPs max:    851,048,486,912
```

TE3:
```
mIoU:     0.79736199
mIoU@0.5: 0.80394138
S-measure: 0.88579707
F-measure (adaptive/mean/max): 0.87493572 / 0.87571217 / 0.88429787
Weighted F-measure: 0.84861989
E-measure (adaptive/mean/max): 0.93929984 / 0.93635873 / 0.94082730
MAE:      0.04030972
HCE:      537.0

Mode: positive
FLOPs mean:   524,186,112,512.00
FLOPs median: 511,550,953,472.00
FLOPs mode:   440,112,668,672 / 536,131,868,672
FLOPs min:    303,394,506,752
FLOPs max:    875,616,223,232
```

TE4:
```
mIoU:     0.77167358
mIoU@0.5: 0.78230361
S-measure: 0.87453370
F-measure (adaptive/mean/max): 0.86261951 / 0.86187596 / 0.87286584
Weighted F-measure: 0.83620214
E-measure (adaptive/mean/max): 0.93228509 / 0.92746598 / 0.93363942
MAE:      0.04732828
HCE:      2307.2

Mode: positive
FLOPs mean:   564,803,842,027.52
FLOPs median: 554,567,555,072.00
FLOPs mode:   557,640,169,472
FLOPs min:    294,944,817,152
FLOPs max:    933,995,896,832
```

TE1-4:
```
mIoU:     0.75550166
mIoU@0.5: 0.76235907
S-measure: 0.86359173
F-measure (adaptive/mean/max): 0.83687980 / 0.83994415 / 0.84866621
Weighted F-measure: 0.80921397
E-measure (adaptive/mean/max): 0.91284198 / 0.91058516 / 0.91502099
MAE:      0.04898911
HCE:      807.7

Mode: positive
FLOPs mean:   511,055,313,157.12
FLOPs median: 498,492,342,272.00
FLOPs mode:   440,112,668,672
FLOPs min:    260,504,881,152
FLOPs max:    933,995,896,832
```

VD:
```
mIoU:     0.76199321
mIoU@0.5: 0.76891182
S-measure: 0.86690020
F-measure (adaptive/mean/max): 0.83712207 / 0.84007308 / 0.84882713
Weighted F-measure: 0.81225547
E-measure (adaptive/mean/max): 0.91757470 / 0.91494212 / 0.91953815
MAE:      0.04739542
HCE:      856.3

Mode: positive
FLOPs mean:   522,045,984,266.89
FLOPs median: 510,014,646,272.00
FLOPs mode:   548,422,326,272
FLOPs min:    299,553,738,752
FLOPs max:    904,806,060,032
```

## DIS5K Augmented, Trained Recurrent

### K=192 (default)

Epoch 8

TE1:
```
mIoU:     0.69108361
mIoU@0.5: 0.69614794
S-measure: 0.83069266
F-measure (adaptive/mean/max): 0.77179054 / 0.78216246 / 0.79056250
Weighted F-measure: 0.74297037
E-measure (adaptive/mean/max): 0.86963923 / 0.87026460 / 0.87416900
MAE:      0.05718392
HCE:      124.7
```

TE2:
```
mIoU:     0.76163235
mIoU@0.5: 0.76662514
S-measure: 0.86282508
F-measure (adaptive/mean/max): 0.83793179 / 0.84056433 / 0.84881600
Weighted F-measure: 0.80957765
E-measure (adaptive/mean/max): 0.91024835 / 0.90817461 / 0.91207404
MAE:      0.05111396
HCE:      292.0
```

TE3:
```
mIoU:     0.79611850
mIoU@0.5: 0.80234060
S-measure: 0.88477974
F-measure (adaptive/mean/max): 0.87286172 / 0.87433473 / 0.88382996
Weighted F-measure: 0.84774686
E-measure (adaptive/mean/max): 0.93847674 / 0.93593914 / 0.94032536
MAE:      0.04058987
HCE:      629.4
```

TE4:
```
mIoU:     0.76646278
mIoU@0.5: 0.77555854
S-measure: 0.86996620
F-measure (adaptive/mean/max): 0.85703308 / 0.85728228 / 0.86906778
Weighted F-measure: 0.83213877
E-measure (adaptive/mean/max): 0.93097319 / 0.92668807 / 0.93229445
MAE:      0.04847735
HCE:      2730.4
```

TE1-4:
```
mIoU:     0.75382431
mIoU@0.5: 0.76016806
S-measure: 0.86206592
F-measure (adaptive/mean/max): 0.83490428 / 0.83858595 / 0.84804713
Weighted F-measure: 0.80810841
E-measure (adaptive/mean/max): 0.91233437 / 0.91026661 / 0.91461060
MAE:      0.04934127
HCE:      944.1
```

VD:
```
mIoU:     0.76066729
mIoU@0.5: 0.76712541
S-measure: 0.86546409
F-measure (adaptive/mean/max): 0.83521047 / 0.83875169 / 0.84831249
Weighted F-measure: 0.81135258
E-measure (adaptive/mean/max): 0.91700056 / 0.91454279 / 0.91907529
MAE:      0.04783072
HCE:      1014.4
```

DIS-TE1-4 K Sweep

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |    HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | -----: | -------------: |
|    0 |         0.00% | 0.74862024 | 0.75398058 | 0.85779138 | 0.82907593 | 0.83222050 | 0.84199217 | 0.80259898 | 0.91091899 | 0.90877391 | 0.91298610 | 0.05029080 | 1110.0 |        2366.03 |
|   48 |         4.69% | 0.75023058 | 0.75586152 | 0.85912347 | 0.83080298 | 0.83438660 | 0.84424364 | 0.80453117 | 0.91130004 | 0.90942998 | 0.91368891 | 0.05002402 | 1075.1 |        2350.24 |
|   64 |         6.25% | 0.75072238 | 0.75645234 | 0.85955071 | 0.83135900 | 0.83501334 | 0.84485181 | 0.80505835 | 0.91142489 | 0.90955047 | 0.91381935 | 0.04993071 | 1059.0 |        2362.34 |
|   80 |         7.81% | 0.75122069 | 0.75704964 | 0.85992514 | 0.83190663 | 0.83560875 | 0.84541905 | 0.80556474 | 0.91154478 | 0.90966291 | 0.91394679 | 0.04984362 | 1043.4 |        2361.00 |
|   96 |         9.38% | 0.75170110 | 0.75762188 | 0.86029678 | 0.83243727 | 0.83616875 | 0.84593258 | 0.80604345 | 0.91168313 | 0.90977166 | 0.91406483 | 0.04975698 | 1027.8 |        2396.94 |
|  112 |        10.94% | 0.75213756 | 0.75814322 | 0.86063384 | 0.83290258 | 0.83665993 | 0.84637595 | 0.80647117 | 0.91179503 | 0.90986570 | 0.91417081 | 0.04967925 | 1012.6 |        2407.48 |
|  128 |        12.50% | 0.75254992 | 0.75863470 | 0.86094959 | 0.83336494 | 0.83711230 | 0.84677753 | 0.80686765 | 0.91191359 | 0.90995309 | 0.91426801 | 0.04960707 |  998.2 |        2507.27 |
|  160 |        15.62% | 0.75322576 | 0.75944782 | 0.86154650 | 0.83419001 | 0.83789761 | 0.84746043 | 0.80752673 | 0.91214045 | 0.91011786 | 0.91444642 | 0.04946880 |  970.7 |        2377.51 |
|  192 |        18.75% | 0.75382430 | 0.76016805 | 0.86206590 | 0.83490428 | 0.83858595 | 0.84804712 | 0.80810841 | 0.91233437 | 0.91026659 | 0.91461059 | 0.04934128 |  944.1 |        2368.60 |
|  384 |        37.50% | 0.75602914 | 0.76283054 | 0.86397313 | 0.83752366 | 0.84095247 | 0.85001275 | 0.81014473 | 0.91307831 | 0.91083809 | 0.91525924 | 0.04884574 |  834.8 |        2521.72 |
| 1024 |       100.00% | 0.75685074 | 0.76384113 | 0.86467161 | 0.83841390 | 0.84176529 | 0.85070541 | 0.81085981 | 0.91330523 | 0.91101705 | 0.91548323 | 0.04863388 |  774.4 |        2504.78 |

#### Dynamic K

##### Dynamic K: edges

TE1:
```
mIoU:     0.69167261
mIoU@0.5: 0.69681049
S-measure: 0.83134305
F-measure (adaptive/mean/max): 0.77330190 / 0.78326162 / 0.79112089
Weighted F-measure: 0.74380347
E-measure (adaptive/mean/max): 0.87019008 / 0.87053498 / 0.87431233
MAE:      0.05703367
HCE:      117.6

Mode: edges
FLOPs mean:   403,603,097,743.36
FLOPs median: 398,645,553,152.00
FLOPs mode:   377,137,252,352 / 417,081,239,552
FLOPs min:    260,504,881,152
FLOPs max:    739,666,214,912
```

TE2:
```
mIoU:     0.76282061
mIoU@0.5: 0.76801134
S-measure: 0.86386551
F-measure (adaptive/mean/max): 0.84010027 / 0.84241837 / 0.85005832
Weighted F-measure: 0.81092328
E-measure (adaptive/mean/max): 0.91089204 / 0.90861994 / 0.91245111
MAE:      0.05076769
HCE:      263.8

Mode: edges
FLOPs mean:   440,936,528,384.00
FLOPs median: 435,119,670,272.00
FLOPs mode:   380,209,866,752 / 432,431,132,672
FLOPs min:    299,553,738,752
FLOPs max:    821,090,496,512
```

TE3:
```
mIoU:     0.79862594
mIoU@0.5: 0.80527744
S-measure: 0.88659178
F-measure (adaptive/mean/max): 0.87630438 / 0.87728000 / 0.88599145
Weighted F-measure: 0.85005564
E-measure (adaptive/mean/max): 0.93964401 / 0.93666942 / 0.94113795
MAE:      0.04002668
HCE:      521.7

Mode: edges
FLOPs mean:   467,619,575,029.76
FLOPs median: 457,780,201,472.00
FLOPs mode:   380,209,866,752 / 453,171,279,872 / 430,126,671,872
FLOPs min:    303,394,506,752
FLOPs max:    775,001,280,512
```

TE4:
```
mIoU:     0.77375664
mIoU@0.5: 0.78453974
S-measure: 0.87583170
F-measure (adaptive/mean/max): 0.86404213 / 0.86393026 / 0.87554224
Weighted F-measure: 0.83824775
E-measure (adaptive/mean/max): 0.93287887 / 0.92805854 / 0.93423284
MAE:      0.04684976
HCE:      2184.9

Mode: edges
FLOPs mean:   521,614,545,121.28
FLOPs median: 503,869,417,472.00
FLOPs mode:   503,869,417,472
FLOPs min:    294,944,817,152
FLOPs max:    901,733,445,632
```

TE1-4:
```
mIoU:     0.75671895
mIoU@0.5: 0.76365975
S-measure: 0.86440801
F-measure (adaptive/mean/max): 0.83843717 / 0.84172256 / 0.85062272
Weighted F-measure: 0.81075754
E-measure (adaptive/mean/max): 0.91340125 / 0.91097072 / 0.91541229
MAE:      0.04866945
HCE:      772.0

Mode: edges
FLOPs mean:   458,443,436,569.60
FLOPs median: 445,489,743,872.00
FLOPs mode:   430,126,671,872
FLOPs min:    260,504,881,152
FLOPs max:    901,733,445,632
```

VD:
```
mIoU:     0.76351270
mIoU@0.5: 0.77050921
S-measure: 0.86789162
F-measure (adaptive/mean/max): 0.83886520 / 0.84196536 / 0.85090808
Weighted F-measure: 0.81394232
E-measure (adaptive/mean/max): 0.91824626 / 0.91537701 / 0.91995559
MAE:      0.04705088
HCE:      828.8

Mode: edges
FLOPs mean:   463,089,830,846.64
FLOPs median: 453,555,356,672.00
FLOPs mode:   428,590,364,672 / 403,254,474,752
FLOPs min:    299,553,738,752
FLOPs max:    899,428,984,832
```


##### Dynamic K: positive

TE1:
```
mIoU:     0.69173634
mIoU@0.5: 0.69687521
S-measure: 0.83137695
F-measure (adaptive/mean/max): 0.77339264 / 0.78335302 / 0.79121725
Weighted F-measure: 0.74389399
E-measure (adaptive/mean/max): 0.87026657 / 0.87060988 / 0.87438976
MAE:      0.05699788
HCE:      117.6

Mode: positive
FLOPs mean:   452,860,096,430.08
FLOPs median: 435,119,670,272.00
FLOPs mode:   331,048,036,352 / 443,953,436,672 / 372,528,330,752
FLOPs min:    260,504,881,152
FLOPs max:    918,632,824,832
```

TE2:
```
mIoU:     0.76289151
mIoU@0.5: 0.76808296
S-measure: 0.86393333
F-measure (adaptive/mean/max): 0.84018794 / 0.84250619 / 0.85014891
Weighted F-measure: 0.81101179
E-measure (adaptive/mean/max): 0.91098892 / 0.90871811 / 0.91255016
MAE:      0.05071112
HCE:      263.9

Mode: positive
FLOPs mean:   502,371,201,658.88
FLOPs median: 492,731,190,272.00
FLOPs mode:   440,112,668,672 / 407,863,396,352 / 447,026,051,072
FLOPs min:    299,553,738,752
FLOPs max:    851,048,486,912
```

TE3:
```
mIoU:     0.79862912
mIoU@0.5: 0.80528157
S-measure: 0.88660020
F-measure (adaptive/mean/max): 0.87631748 / 0.87729433 / 0.88600725
Weighted F-measure: 0.85006877
E-measure (adaptive/mean/max): 0.93964760 / 0.93667352 / 0.94114261
MAE:      0.04002607
HCE:      522.1

Mode: positive
FLOPs mean:   524,186,112,512.00
FLOPs median: 511,550,953,472.00
FLOPs mode:   440,112,668,672 / 536,131,868,672
FLOPs min:    303,394,506,752
FLOPs max:    875,616,223,232
```

TE4:
```
mIoU:     0.77374952
mIoU@0.5: 0.78453947
S-measure: 0.87584947
F-measure (adaptive/mean/max): 0.86406552 / 0.86395280 / 0.87556932
Weighted F-measure: 0.83825938
E-measure (adaptive/mean/max): 0.93289001 / 0.92806621 / 0.93424377
MAE:      0.04684668
HCE:      2183.8

Mode: positive
FLOPs mean:   564,803,842,027.52
FLOPs median: 554,567,555,072.00
FLOPs mode:   557,640,169,472
FLOPs min:    294,944,817,152
FLOPs max:    933,995,896,832
```

TE1-4:
```
mIoU:     0.75675162
mIoU@0.5: 0.76369480
S-measure: 0.86443998
F-measure (adaptive/mean/max): 0.83849090 / 0.84177659 / 0.85068008
Weighted F-measure: 0.81080848
E-measure (adaptive/mean/max): 0.91344828 / 0.91101693 / 0.91545964
MAE:      0.04864544
HCE:      771.8

Mode: positive
FLOPs mean:   511,055,313,157.12
FLOPs median: 498,492,342,272.00
FLOPs mode:   440,112,668,672
FLOPs min:    260,504,881,152
FLOPs max:    933,995,896,832
```

VD:
```
mIoU:     0.76349148
mIoU@0.5: 0.77049058
S-measure: 0.86789366
F-measure (adaptive/mean/max): 0.83886226 / 0.84195847 / 0.85090031
Weighted F-measure: 0.81392911
E-measure (adaptive/mean/max): 0.91823008 / 0.91535748 / 0.91993681
MAE:      0.04704996
HCE:      828.7

Mode: positive
FLOPs mean:   522,045,984,266.89
FLOPs median: 510,014,646,272.00
FLOPs mode:   548,422,326,272
FLOPs min:    299,553,738,752
FLOPs max:    904,806,060,032
```

##### Dynamic K: edges, recurrent

TE1:
```
mIoU:     0.69920876
mIoU@0.5: 0.69997003
S-measure: 0.83190172
F-measure (adaptive/mean/max): 0.78822310 / 0.78915431 / 0.79320921
Weighted F-measure: 0.74963135
E-measure (adaptive/mean/max): 0.87399883 / 0.87183983 / 0.87455285
MAE:      0.05632903
HCE:      104.8

Mode: edges
FLOPs mean:   1,103,727,700,439.04
FLOPs median: 1,052,020,027,392.00
FLOPs mode:   624,623,685,632
FLOPs min:    261,259,855,872
FLOPs max:    4,436,325,711,872
```

TE2:
```
mIoU:     0.77013483
mIoU@0.5: 0.77087641
S-measure: 0.86370480
F-measure (adaptive/mean/max): 0.84904305 / 0.84783555 / 0.85183705
Weighted F-measure: 0.81630739
E-measure (adaptive/mean/max): 0.91280077 / 0.91003617 / 0.91275502
MAE:      0.04973226
HCE:      238.3

Mode: edges
FLOPs mean:   1,385,884,223,508.48
FLOPs median: 1,300,947,628,032.00
FLOPs mode:   858,368,243,712
FLOPs min:    471,568,863,232
FLOPs max:    4,412,364,163,072
```

TE3:
```
mIoU:     0.80850443
mIoU@0.5: 0.80952904
S-measure: 0.88674432
F-measure (adaptive/mean/max): 0.88578710 / 0.88422461 / 0.88865129
Weighted F-measure: 0.85715531
E-measure (adaptive/mean/max): 0.94169054 / 0.93870109 / 0.94165921
MAE:      0.03851098
HCE:      467.6

Mode: edges
FLOPs mean:   1,680,959,547,432.96
FLOPs median: 1,532,475,922,432.00
FLOPs mode:   780,425,306,112 / 1,237,591,406,592 / 669,440,561,152 / 2,383,665,139,712
FLOPs min:    506,083,786,752
FLOPs max:    3,892,239,050,752
```

TE4:
```
mIoU:     0.79132234
mIoU@0.5: 0.79335419
S-measure: 0.87756939
F-measure (adaptive/mean/max): 0.87750559 / 0.87581279 / 0.88113129
Weighted F-measure: 0.85047791
E-measure (adaptive/mean/max): 0.93554475 / 0.93232655 / 0.93556430
MAE:      0.04363621
HCE:      1917.5

Mode: edges
FLOPs mean:   2,420,763,814,195.20
FLOPs median: 2,196,006,879,232.00
FLOPs mode:   2,008,010,258,432 / 2,275,300,810,752 / 3,439,127,672,832 / 2,754,636,070,912
FLOPs min:    410,136,297,472
FLOPs max:    7,471,143,841,792
```

TE1-4:
```
mIoU:     0.76729259
mIoU@0.5: 0.76843242
S-measure: 0.86498006
F-measure (adaptive/mean/max): 0.85013971 / 0.84925682 / 0.85368768
Weighted F-measure: 0.81839299
E-measure (adaptive/mean/max): 0.91600872 / 0.91322591 / 0.91606596
MAE:      0.04705212
HCE:      682.0

Mode: edges
FLOPs mean:   1,647,833,821,393.92
FLOPs median: 1,443,017,270,272.00
FLOPs mode:   624,623,685,632 / 858,368,243,712 / 1,359,232,868,352
FLOPs min:    261,259,855,872
FLOPs max:    7,471,143,841,792
```

VD:
```
mIoU:     0.77454472
mIoU@0.5: 0.77571509
S-measure: 0.86853668
F-measure (adaptive/mean/max): 0.85076504 / 0.84979025 / 0.85430988
Weighted F-measure: 0.82191978
E-measure (adaptive/mean/max): 0.92083893 / 0.91780906 / 0.92070018
MAE:      0.04532764
HCE:      738.2

Mode: edges
FLOPs mean:   1,691,462,209,492.43
FLOPs median: 1,493,104,243,712.00
FLOPs mode:   2,267,808,847,872 / 2,953,795,971,072 / 1,406,269,949,952
FLOPs min:    443,883,067,392
FLOPs max:    7,284,951,754,752
```

##### Dynamic K: positive, recurrent

TE1:
```
mIoU:     0.69944500
mIoU@0.5: 0.70020624
S-measure: 0.83202130
F-measure (adaptive/mean/max): 0.78861641 / 0.78955381 / 0.79362268
Weighted F-measure: 0.75000179
E-measure (adaptive/mean/max): 0.87426549 / 0.87210867 / 0.87482691
MAE:      0.05617015
HCE:      106.1

Mode: positive
FLOPs mean:   2,589,038,148,075.52
FLOPs median: 2,223,058,834,432.00
FLOPs mode:   2,087,009,697,792 / 2,063,751,135,232 / 5,067,294,124,032 / 2,509,479,186,432
FLOPs min:    261,259,855,872
FLOPs max:    10,209,264,402,432
```

TE2:
```
mIoU:     0.77004440
mIoU@0.5: 0.77078408
S-measure: 0.86380172
F-measure (adaptive/mean/max): 0.84924067 / 0.84802508 / 0.85202851
Weighted F-measure: 0.81642268
E-measure (adaptive/mean/max): 0.91300918 / 0.91020047 / 0.91292200
MAE:      0.04959454
HCE:      241.0

Mode: positive
FLOPs mean:   3,257,093,561,200.64
FLOPs median: 2,934,681,987,072.00
FLOPs mode:   3,330,421,123,072 / 2,195,613,612,032 / 3,347,542,341,632
FLOPs min:    471,568,863,232
FLOPs max:    9,143,446,587,392
```

TE3:
```
mIoU:     0.80853180
mIoU@0.5: 0.80955753
S-measure: 0.88678049
F-measure (adaptive/mean/max): 0.88589868 / 0.88434031 / 0.88877513
Weighted F-measure: 0.85725843
E-measure (adaptive/mean/max): 0.94171030 / 0.93872106 / 0.94168014
MAE:      0.03850669
HCE:      469.7

Mode: positive
FLOPs mean:   3,491,547,283,804.16
FLOPs median: 3,298,332,782,592.00
FLOPs mode:   2,365,799,514,112 / 3,816,459,128,832 / 3,267,053,381,632 / 3,665,919,404,032
FLOPs min:    506,083,786,752
FLOPs max:    9,165,520,289,792
```

TE4:
```
mIoU:     0.79123715
mIoU@0.5: 0.79327228
S-measure: 0.87759370
F-measure (adaptive/mean/max): 0.87757964 / 0.87589030 / 0.88121709
Weighted F-measure: 0.85050566
E-measure (adaptive/mean/max): 0.93555445 / 0.93232920 / 0.93557146
MAE:      0.04363934
HCE:      1917.8

Mode: positive
FLOPs mean:   4,002,248,080,240.64
FLOPs median: 3,732,064,596,992.00
FLOPs mode:   2,166,642,931,712 / 4,233,818,826,752 / 4,907,123,802,112 / 3,292,882,255,872
FLOPs min:    568,768,970,752
FLOPs max:    10,822,854,172,672
```

TE1-4:
```
mIoU:     0.76731459
mIoU@0.5: 0.76845504
S-measure: 0.86504931
F-measure (adaptive/mean/max): 0.85033385 / 0.84945238 / 0.85389115
Weighted F-measure: 0.81854714
E-measure (adaptive/mean/max): 0.91613485 / 0.91333985 / 0.91618215
MAE:      0.04697768
HCE:      683.6

Mode: positive
FLOPs mean:   3,334,981,768,330.24
FLOPs median: 3,089,978,749,952.00
FLOPs mode:   2,291,172,093,952 / 1,282,777,567,232 / 2,843,507,668,992
FLOPs min:    261,259,855,872
FLOPs max:    10,822,854,172,672
```

VD:
```
mIoU:     0.77450514
mIoU@0.5: 0.77567688
S-measure: 0.86854735
F-measure (adaptive/mean/max): 0.85083846 / 0.84986243 / 0.85438519
Weighted F-measure: 0.82196490
E-measure (adaptive/mean/max): 0.92083347 / 0.91780267 / 0.92069395
MAE:      0.04531661
HCE:      745.8

Mode: positive
FLOPs mean:   3,519,915,709,657.87
FLOPs median: 3,160,876,321,792.00
FLOPs mode:   3,258,349,586,432 / 1,710,444,419,072 / 2,681,549,617,152 / 2,874,716,936,192
FLOPs min:    469,990,428,672
FLOPs max:    9,497,826,209,792
```

## Skin Augmented

Realistically, the K-value should be dropped, but whatever.

### K=192 (default)

Epoch 8

Eval:
```
mIoU:     0.95372670
mIoU@0.5: 0.95906781
S-measure: 0.96782194
F-measure (adaptive/mean/max): 0.96685496 / 0.96831853 / 0.97630796
Weighted F-measure: 0.96920336
E-measure (adaptive/mean/max): 0.98692524 / 0.98457335 / 0.98807587
MAE:      0.00603988
HCE:      333.1
```

VD:
```
mIoU:     0.95839122
mIoU@0.5: 0.96451954
S-measure: 0.97811916
F-measure (adaptive/mean/max): 0.97463194 / 0.97635636 / 0.98410147
Weighted F-measure: 0.97760237
E-measure (adaptive/mean/max): 0.99506088 / 0.99233141 / 0.99592080
MAE:      0.00430692
HCE:      510.1
```

```
epoch=008 train_final_bce=0.0130 train_final_iou=0.0374 train_final_ssim=0.2076 train_localized_bce=0.0687 train_localized_ssim=0.1730 train_refinement_loss=0.1552 primary_tiles=128.0 auxiliary_tiles=128.0 auxiliary_loss=0.1734 train_final_global_loss=0.0836 train_final_loss=0.1612 train_refinement_region_fraction=0.1623 train_ssim_region_fraction=0.2692 train_gate64_mean=0.7038 train_gate128_mean=0.7892 train_gate256_mean=0.9185 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Router alpha=0.000 boundary=0.0344 utility=3.7101 boundary_weight=1.000 utility_weight=0.000 boundary_contribution=0.0086 utility_contribution=0.0000 sampled_rho=0.0386 exploration=128.0 sampled_positive_capture=0.6248
epoch=008 eval_loss=0.4334 eval_iou=0.9777 eval_dice=0.9887 eval_gate64_mean=0.7359 eval_gate128_mean=0.8360 eval_gate256_mean=0.9370 semantic_selected_tiles=128.0 final_selected_tiles=128.0
Train gate fractions below (0.75, 0.50, 0.25): 64=(0.4086, 0.2039, 0.0480)  128=(0.2063, 0.0523, 0.0112)  256=(0.1151, 0.0479, 0.0264)
Eval gate fractions below (0.75, 0.50, 0.25): 64=(0.3366, 0.1542, 0.0307)  128=(0.1104, 0.0375, 0.0086)  256=(0.0848, 0.0311, 0.0174)
IoU32: 0.9071  IoU64: 0.9479  IoU128: 0.9622  IoU256: 0.9764  IoUfinal: 0.9777
Recovery 32->64: 0.5925  64->128: 0.5495  128->256: 0.5503  256->final: 0.1066
epoch=008 saved new best checkpoint
```

Skin Eval K-Sweep:

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |   HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ----: | -------------: |
|    0 |         0.00% | 0.95218741 | 0.95716269 | 0.96642809 | 0.96662467 | 0.96746042 | 0.97480271 | 0.96815747 | 0.98685062 | 0.98446315 | 0.98790763 | 0.00619577 | 389.3 |         555.43 |
|   48 |         4.69% | 0.95263010 | 0.95775872 | 0.96685286 | 0.96664124 | 0.96776000 | 0.97534068 | 0.96847902 | 0.98684586 | 0.98447557 | 0.98793182 | 0.00617034 | 377.4 |         492.78 |
|   64 |         6.25% | 0.95281262 | 0.95800459 | 0.96710575 | 0.96668776 | 0.96789636 | 0.97557362 | 0.96861908 | 0.98685839 | 0.98448688 | 0.98794922 | 0.00615107 | 368.4 |         392.06 |
|   80 |         7.81% | 0.95299607 | 0.95821371 | 0.96724985 | 0.96669264 | 0.96797324 | 0.97572228 | 0.96873328 | 0.98686609 | 0.98450132 | 0.98797052 | 0.00613062 | 363.4 |         404.11 |
|   96 |         9.38% | 0.95315738 | 0.95840767 | 0.96734887 | 0.96670488 | 0.96804510 | 0.97585665 | 0.96882888 | 0.98686570 | 0.98450390 | 0.98797971 | 0.00611566 | 357.8 |         402.52 |
|  112 |        10.94% | 0.95331862 | 0.95860119 | 0.96747857 | 0.96675588 | 0.96813087 | 0.97598104 | 0.96893703 | 0.98688468 | 0.98452382 | 0.98800431 | 0.00609557 | 352.8 |         409.89 |
|  128 |        12.50% | 0.95345897 | 0.95876389 | 0.96758178 | 0.96681358 | 0.96821214 | 0.97609728 | 0.96903981 | 0.98689734 | 0.98453614 | 0.98802074 | 0.00607940 | 346.5 |         415.85 |
|  160 |        15.62% | 0.95366156 | 0.95899426 | 0.96776015 | 0.96686897 | 0.96830399 | 0.97624232 | 0.96917247 | 0.98692164 | 0.98456347 | 0.98805734 | 0.00605265 | 338.1 |         413.10 |
|  192 |        18.75% | 0.95372674 | 0.95906785 | 0.96782198 | 0.96685497 | 0.96831854 | 0.97630797 | 0.96920338 | 0.98692525 | 0.98457338 | 0.98807590 | 0.00603987 | 333.1 |         405.15 |
|  384 |        37.50% | 0.95393652 | 0.95929776 | 0.96799648 | 0.96688409 | 0.96838334 | 0.97645782 | 0.96931034 | 0.98695259 | 0.98461054 | 0.98813278 | 0.00600046 | 318.5 |         398.19 |
| 1024 |       100.00% | 0.95394149 | 0.95930327 | 0.96800266 | 0.96688749 | 0.96838578 | 0.97646146 | 0.96931317 | 0.98695469 | 0.98461242 | 0.98813495 | 0.00599848 | 318.0 |         412.63 |

#### Dynamic K

##### Dynamic K: edges

Eval:
```
mIoU:     0.95390508
mIoU@0.5: 0.95924143
S-measure: 0.96796161
F-measure (adaptive/mean/max): 0.96687691 / 0.96835044 / 0.97638914
Weighted F-measure: 0.96927727
E-measure (adaptive/mean/max): 0.98695401 / 0.98461357 / 0.98813564
MAE:      0.00600547
HCE:      321.9

Mode: edges
FLOPs mean:   374,290,446,177.35
FLOPs median: 373,680,561,152.00
FLOPs mode:   384,818,788,352
FLOPs min:    291,104,049,152
FLOPs max:    475,447,734,272
```

VD:
```
mIoU:     0.95855424
mIoU@0.5: 0.96463410
S-measure: 0.97817456
F-measure (adaptive/mean/max): 0.97466977 / 0.97625443 / 0.98389781
Weighted F-measure: 0.97759336
E-measure (adaptive/mean/max): 0.99509708 / 0.99237738 / 0.99595563
MAE:      0.00425332
HCE:      534.5

Mode: edges
FLOPs mean:   374,863,206,948.06
FLOPs median: 372,528,330,752.00
FLOPs mode:   421,676,982,272 / 316,453,117,952 / 381,746,173,952
FLOPs min:    284,190,666,752
FLOPs max:    620,615,585,792
```

##### Dynamic K: positive

Eval:
```
mIoU:     0.95391235
mIoU@0.5: 0.95926679
S-measure: 0.96798730
F-measure (adaptive/mean/max): 0.96689567 / 0.96838257 / 0.97644868
Weighted F-measure: 0.96929893
E-measure (adaptive/mean/max): 0.98695532 / 0.98461077 / 0.98813220
MAE:      0.00600172
HCE:      318.3

Mode: positive
FLOPs mean:   475,877,221,938.48
FLOPs median: 440,880,822,272.00
FLOPs mode:   361,006,026,752 / 472,375,119,872 / 522,305,103,872 / 506,173,878,272 / 429,358,518,272 / 420,153,853,952 / 403,254,474,752 / 370,992,023,552 / 448,562,358,272 / 393,268,477,952 / 500,796,803,072 / 427,054,057,472 / 413,240,471,552 / 384,050,634,752 / 962,417,580,032
FLOPs min:    291,104,049,152
FLOPs max:    1,062,264,369,152
```

VD:
```
mIoU:     0.95869660
mIoU@0.5: 0.96489498
S-measure: 0.97838306
F-measure (adaptive/mean/max): 0.97477760 / 0.97652406 / 0.98431010
Weighted F-measure: 0.97778483
E-measure (adaptive/mean/max): 0.99514999 / 0.99241576 / 0.99602209
MAE:      0.00422479
HCE:      470.4

Mode: positive
FLOPs mean:   440,246,859,473.13
FLOPs median: 426,669,980,672.00
FLOPs mode:   335,656,957,952 / 404,022,628,352 / 379,441,713,152
FLOPs min:    284,190,666,752
FLOPs max:    910,183,135,232
```

##### Dynamic K: edges, recurrent

Eval:
```
mIoU:     0.95795792
mIoU@0.5: 0.96097966
S-measure: 0.96809935
F-measure (adaptive/mean/max): 0.97245236 / 0.97087974 / 0.97590421
Weighted F-measure: 0.97197993
E-measure (adaptive/mean/max): 0.98799008 / 0.98524800 / 0.98832440
MAE:      0.00544447
HCE:      284.1

Mode: edges
FLOPs mean:   846,385,988,838.76
FLOPs median: 840,168,517,632.00
FLOPs mode:   773,648,166,912
FLOPs min:    391,237,210,112
FLOPs max:    1,503,763,607,552
```

VD:
```
mIoU:     0.96247183
mIoU@0.5: 0.96618571
S-measure: 0.97808190
F-measure (adaptive/mean/max): 0.98076782 / 0.97895590 / 0.98379030
Weighted F-measure: 0.98058907
E-measure (adaptive/mean/max): 0.99583928 / 0.99298281 / 0.99610074
MAE:      0.00368254
HCE:      443.7

Mode: edges
FLOPs mean:   869,773,798,443.27
FLOPs median: 823,263,537,152.00
FLOPs mode:   854,453,082,112
FLOPs min:    339,401,633,792
FLOPs max:    3,398,626,168,832
```

##### Dynamic K: positive, recurrent

Eval:
```
mIoU:     0.95793121
mIoU@0.5: 0.96095651
S-measure: 0.96810312
F-measure (adaptive/mean/max): 0.97246603 / 0.97090098 / 0.97595324
Weighted F-measure: 0.97199590
E-measure (adaptive/mean/max): 0.98798941 / 0.98524752 / 0.98832342
MAE:      0.00544553
HCE:      284.2

Mode: positive
FLOPs mean:   3,302,413,551,962.14
FLOPs median: 2,646,156,291,072.00
FLOPs mode:   3,893,996,654,592 / 922,263,918,592 / 958,273,021,952 / 807,080,323,072 / 4,815,201,452,032
FLOPs min:    478,903,519,232
FLOPs max:    13,838,868,672,512
```

VD:
```
mIoU:     0.96260065
mIoU@0.5: 0.96633820
S-measure: 0.97747012
F-measure (adaptive/mean/max): 0.98089046 / 0.97914739 / 0.98407956
Weighted F-measure: 0.98074737
E-measure (adaptive/mean/max): 0.99588225 / 0.99303241 / 0.99615641
MAE:      0.00366309
HCE:      393.9

Mode: positive
FLOPs mean:   2,672,685,987,306.37
FLOPs median: 2,440,298,621,952.00
FLOPs mode:   1,832,892,936,192 / 3,087,659,497,472 / 2,516,761,853,952 / 4,361,159,954,432
FLOPs min:    376,494,845,952
FLOPs max:    11,065,796,851,712
```

## Skin Augmented, Trained Recurrent

### K=192 (default)

Eval:
```
mIoU:     0.95333898
mIoU@0.5: 0.95851020
S-measure: 0.96820392
F-measure (adaptive/mean/max): 0.96585089 / 0.96746586 / 0.97580145
Weighted F-measure: 0.96852824
E-measure (adaptive/mean/max): 0.98689140 / 0.98452818 / 0.98810361
MAE:      0.00605730
HCE:      329.7
```

VD:
```
mIoU:     0.95859476
mIoU@0.5: 0.96467900
S-measure: 0.97803523
F-measure (adaptive/mean/max): 0.97402361 / 0.97597464 / 0.98401344
Weighted F-measure: 0.97750357
E-measure (adaptive/mean/max): 0.99503689 / 0.99236016 / 0.99596848
MAE:      0.00428174
HCE:      500.7
```

Eval K-sweep

|    K | Tile coverage |       mIoU |   mIoU@0.5 |  S-measure | F adaptive |     F mean |      F max | Weighted F | E adaptive |     E mean |      E max |        MAE |   HCE | Evaluation (s) |
| ---: | ------------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ----: | -------------: |
|    0 |         0.00% | 0.95218735 | 0.95716260 | 0.96642806 | 0.96662462 | 0.96746036 | 0.97480266 | 0.96815743 | 0.98685061 | 0.98446314 | 0.98790763 | 0.00619577 | 389.3 |         435.21 |
|   48 |         4.69% | 0.95263791 | 0.95771904 | 0.96681718 | 0.96651525 | 0.96761986 | 0.97525902 | 0.96840340 | 0.98681751 | 0.98446120 | 0.98792538 | 0.00616823 | 377.3 |         440.45 |
|   64 |         6.25% | 0.95283190 | 0.95796452 | 0.96706340 | 0.96646529 | 0.96769648 | 0.97547461 | 0.96852020 | 0.98681812 | 0.98446893 | 0.98794461 | 0.00614709 | 367.6 |         441.53 |
|   80 |         7.81% | 0.95293144 | 0.95807698 | 0.96711325 | 0.96632247 | 0.96765013 | 0.97553511 | 0.96850712 | 0.98680843 | 0.98447661 | 0.98796481 | 0.00612786 | 362.7 |         458.86 |
|   96 |         9.38% | 0.95306789 | 0.95822676 | 0.96719217 | 0.96625196 | 0.96764754 | 0.97563281 | 0.96855603 | 0.98688911 | 0.98450876 | 0.98801904 | 0.00610948 | 356.8 |         439.95 |
|  112 |        10.94% | 0.95319070 | 0.95836293 | 0.96727153 | 0.96620934 | 0.96765369 | 0.97570731 | 0.96860092 | 0.98691427 | 0.98451914 | 0.98804123 | 0.00609318 | 351.2 |         427.21 |
|  128 |        12.50% | 0.95321072 | 0.95839343 | 0.96727861 | 0.96610826 | 0.96759246 | 0.97570874 | 0.96855517 | 0.98690634 | 0.98451720 | 0.98805101 | 0.00608213 | 344.8 |         442.50 |
|  160 |        15.62% | 0.95330180 | 0.95848972 | 0.96735804 | 0.96597228 | 0.96753050 | 0.97576115 | 0.96854625 | 0.98690074 | 0.98452623 | 0.98808187 | 0.00606410 | 335.6 |         431.47 |
|  192 |        18.75% | 0.95333898 | 0.95851020 | 0.96820392 | 0.96585089 | 0.96746586 | 0.97580145 | 0.96852824 | 0.98689140 | 0.98452818 | 0.98810361 | 0.00605730 | 329.7 |         454.04 |
|  384 |        37.50% | 0.95344913 | 0.95857809 | 0.96824387 | 0.96563076 | 0.96731496 | 0.97589139 | 0.96849763 | 0.98688614 | 0.98453565 | 0.98817536 | 0.00604696 | 316.8 |         434.21 |
| 1024 |       100.00% | 0.95345987 | 0.95858674 | 0.96825247 | 0.96562878 | 0.96731167 | 0.97589588 | 0.96850033 | 0.98689034 | 0.98453811 | 0.98818109 | 0.00604414 | 316.6 |         461.43 |

#### Static Recurrent

Eval:
```
mIoU:     0.95693892
mIoU@0.5: 0.95939794
S-measure: 0.96849064
F-measure (adaptive/mean/max): 0.97025745 / 0.96877997 / 0.97463344
Weighted F-measure: 0.97025526
E-measure (adaptive/mean/max): 0.98774797 / 0.98501197 / 0.98817440
MAE:      0.00558350
HCE:      275.3
```

VD:
```
mIoU:     0.96314286
mIoU@0.5: 0.96681462
S-measure: 0.97795194
F-measure (adaptive/mean/max): 0.97976331 / 0.97820594 / 0.98354492
Weighted F-measure: 0.98032099
E-measure (adaptive/mean/max): 0.99589119 / 0.99308586 / 0.99625793
MAE:      0.00363304
HCE:      393.6
```

#### Dynamic K

##### Dynamic K: edges



##### Dynamic K: positive


##### Dynamic K: edges, recurrent



##### Dynamic K: positive, recurrent




# IS-Net

For the augmentation ablation, I should have set `interm_sup = True`, but I 
didn't realize that I should until I had basically all the runs done. Due to
the cost of re-running all of this, I decided to just do another run with 
`interm_sup = False`, but with no augmentations as a baseline for augmentations,
primarily as the control. 

## DIS (augmented, `BINARIZE_PREDICTION` False)

Best epoch: 10

### TE1

``` 
1.18s/it
mIoU:     0.57210222
mIoU@0.5: 0.59340868
S-measure: 0.78279186
F-measure (adaptive/mean/max): 0.68291030 / 0.70917117 / 0.73012832
Weighted F-measure: 0.64460222
E-measure (adaptive/mean/max): 0.81641882 / 0.81933564 / 0.83448164
MAE:      0.07372450
HCE:      153.8

Time: 593.47s
Inference time: 210.3350s
```

### TE2

```
mIoU:     0.63479415
mIoU@0.5: 0.65389499
S-measure: 0.80858722
F-measure (adaptive/mean/max): 0.75806775 / 0.76444632 / 0.78311656
Weighted F-measure: 0.70672765
E-measure (adaptive/mean/max): 0.86330547 / 0.85122231 / 0.86649860
MAE:      0.07717942
HCE:      341.8
```

### TE3

```
mIoU:     0.66980212
mIoU@0.5: 0.69293253
S-measure: 0.83051415
F-measure (adaptive/mean/max): 0.79598935 / 0.80019785 / 0.82209422
Weighted F-measure: 0.74602952
E-measure (adaptive/mean/max): 0.89221551 / 0.87894529 / 0.89640821
MAE:      0.06922705
HCE:      664.3
```

### TE4

```
mIoU:     0.66485576
mIoU@0.5: 0.69582549
S-measure: 0.83073366
F-measure (adaptive/mean/max): 0.79798808 / 0.79445401 / 0.82139495
Weighted F-measure: 0.74810593
E-measure (adaptive/mean/max): 0.89259216 / 0.87121931 / 0.89680280
MAE:      0.07527644
HCE:      2695.3
```

Reference HCE time (HCE only):
```
Time: 2967.97s
Inference time: 208.9988s
```

### TE1-4

```
mIoU:     0.63538856
mIoU@0.5: 0.65901543
S-measure: 0.81315672
F-measure (adaptive/mean/max): 0.75873886 / 0.76706734 / 0.78891405
Weighted F-measure: 0.71136633
E-measure (adaptive/mean/max): 0.86613299 / 0.85518064 / 0.87335710
MAE:      0.07385185
HCE:      963.8
```

### VD

```
mIoU:     0.62098096
mIoU@0.5: 0.64583589
S-measure: 0.80581892
F-measure (adaptive/mean/max): 0.74759739 / 0.75707933 / 0.77999108
Weighted F-measure: 0.69842266
E-measure (adaptive/mean/max): 0.85032681 / 0.84481901 / 0.86391376
MAE:      0.08079615
HCE:      1058.8
```

## DIS (augmented, `BINARIZE_PREDICTION` True)

Best epoch: 10

### TE1

```
mIoU:     0.59346237
mIoU@0.5: 0.59346237
S-measure: 0.77415888
F-measure (adaptive/mean/max): 0.72678975 / 0.72459743 / 0.72678975
Weighted F-measure: 0.66644455
E-measure (adaptive/mean/max): 0.83435194 / 0.83206932 / 0.83435194
MAE:      0.07135841
HCE:      153.3
```

### TE2

```
mIoU:     0.65397844
mIoU@0.5: 0.65397843
S-measure: 0.79723668
F-measure (adaptive/mean/max): 0.78124009 / 0.77901035 / 0.78124009
Weighted F-measure: 0.72540765
E-measure (adaptive/mean/max): 0.86483042 / 0.86242874 / 0.86483042
MAE:      0.07399129
HCE:      340.9
```

### TE3

```
mIoU:     0.69301733
mIoU@0.5: 0.69301733
S-measure: 0.81787615
F-measure (adaptive/mean/max): 0.81897193 / 0.81663225 / 0.81897193
Weighted F-measure: 0.76765969
E-measure (adaptive/mean/max): 0.89599719 / 0.89347377 / 0.89599719
MAE:      0.06485511
HCE:      662.6
```

### TE4

```
mIoU:     0.69597982
mIoU@0.5: 0.69597982
S-measure: 0.81659508
F-measure (adaptive/mean/max): 0.82028543 / 0.81798962 / 0.82028543
Weighted F-measure: 0.77716706
E-measure (adaptive/mean/max): 0.89471153 / 0.89219312 / 0.89471153
MAE:      0.06875941
HCE:      2691.3
```

### TE1-4

```
mIoU:     0.65910948
mIoU@0.5: 0.65910948
S-measure: 0.80146671
F-measure (adaptive/mean/max): 0.78682180 / 0.78455741 / 0.78682180
Weighted F-measure: 0.73416974
E-measure (adaptive/mean/max): 0.87247275 / 0.87004122 / 0.87247275
MAE:      0.06974105
HCE:      962.0
```

### VD

```
mIoU:     0.64591939
mIoU@0.5: 0.64591939
S-measure: 0.79370058
F-measure (adaptive/mean/max): 0.77731580 / 0.77511788 / 0.77731580
Weighted F-measure: 0.72280988
E-measure (adaptive/mean/max): 0.86370537 / 0.86130808 / 0.86370537
MAE:      0.07629116
HCE:      1057.4
```

## DIS (augmented, Hue withheld, `BINARIZE_PREDICTION` False)

Hue rotation augmentation withheld. Epoch 10

### TE1

```
mIoU:     0.56595916
mIoU@0.5: 0.58924184
S-measure: 0.77765278
F-measure (adaptive/mean/max): 0.67589860 / 0.70186348 / 0.72354607
Weighted F-measure: 0.63836479
E-measure (adaptive/mean/max): 0.81625873 / 0.81471929 / 0.83121986
MAE:      0.07607572
HCE:      152.5
```

### TE2

```
mIoU:     0.63519095
mIoU@0.5: 0.65630140
S-measure: 0.80922426
F-measure (adaptive/mean/max): 0.75890589 / 0.76683131 / 0.78653772
Weighted F-measure: 0.70821385
E-measure (adaptive/mean/max): 0.86110743 / 0.84978659 / 0.86607713
MAE:      0.07689897
HCE:      343.7
```

### TE3

```
mIoU:     0.66097995
mIoU@0.5: 0.68497181
S-measure: 0.82866336
F-measure (adaptive/mean/max): 0.79467176 / 0.79735752 / 0.81936572
Weighted F-measure: 0.74073068
E-measure (adaptive/mean/max): 0.89164188 / 0.87438116 / 0.89578648
MAE:      0.06884177
HCE:      670.2
```

### TE4

```
mIoU:     0.65458824
mIoU@0.5: 0.68552789
S-measure: 0.82601194
F-measure (adaptive/mean/max): 0.79966299 / 0.79110538 / 0.81868332
Weighted F-measure: 0.74254630
E-measure (adaptive/mean/max): 0.89243769 / 0.86365392 / 0.89441118
MAE:      0.07648039
HCE:      2749.7
```

### TE1-4

```
mIoU:     0.62917957
mIoU@0.5: 0.65401073
S-measure: 0.81038808
F-measure (adaptive/mean/max): 0.75728480 / 0.76428942 / 0.78677423
Weighted F-measure: 0.70746390
E-measure (adaptive/mean/max): 0.86536143 / 0.85063524 / 0.87155779
MAE:      0.07457422
HCE:      979.0
```

### VD

```
mIoU:     0.61809069
mIoU@0.5: 0.64436046
S-measure: 0.80595685
F-measure (adaptive/mean/max): 0.75349839 / 0.75795827 / 0.78178714
Weighted F-measure: 0.69800230
E-measure (adaptive/mean/max): 0.85929012 / 0.84427791 / 0.86640011
MAE:      0.07983320
HCE:      1065.9
```

## DIS (augmented, Hue withheld, `BINARIZE_PREDICTION` True)

Hue rotation augmentation withheld. Epoch 10

### TE1

```
mIoU:     0.58930674
mIoU@0.5: 0.58930674
S-measure: 0.77110287
F-measure (adaptive/mean/max): 0.72156743 / 0.71939551 / 0.72156743
Weighted F-measure: 0.66212754
E-measure (adaptive/mean/max): 0.83090902 / 0.82863985 / 0.83090902
MAE:      0.07339525
HCE:      152.3
```

### TE2

```
mIoU:     0.65638939
mIoU@0.5: 0.65638939
S-measure: 0.79724349
F-measure (adaptive/mean/max): 0.78447538 / 0.78223300 / 0.78447538
Weighted F-measure: 0.72829092
E-measure (adaptive/mean/max): 0.86460471 / 0.86220391 / 0.86460471
MAE:      0.07340131
HCE:      343.0
```

### TE3

```
mIoU:     0.68508508
mIoU@0.5: 0.68508509
S-measure: 0.81535316
F-measure (adaptive/mean/max): 0.81767369 / 0.81533907 / 0.81767369
Weighted F-measure: 0.76363755
E-measure (adaptive/mean/max): 0.89192538 / 0.88941786 / 0.89192538
MAE:      0.06415773
HCE:      669.4
```

### TE4

```
mIoU:     0.68571978
mIoU@0.5: 0.68571978
S-measure: 0.81026361
F-measure (adaptive/mean/max): 0.81832221 / 0.81603407 / 0.81832221
Weighted F-measure: 0.77174940
E-measure (adaptive/mean/max): 0.88905042 / 0.88655413 / 0.88905042
MAE:      0.06987839
HCE:      2743.9
```

### TE1-4

```
mIoU:     0.65412527
mIoU@0.5: 0.65412527
S-measure: 0.79849080
F-measure (adaptive/mean/max): 0.78550969 / 0.78325043 / 0.78550969
Weighted F-measure: 0.73145138
E-measure (adaptive/mean/max): 0.86912239 / 0.86670394 / 0.86912239
MAE:      0.07020817
HCE:      977.2
```

### VD

```
mIoU:     0.64447100
mIoU@0.5: 0.64447100
S-measure: 0.79281401
F-measure (adaptive/mean/max): 0.77942009 / 0.77721395 / 0.77942009
Weighted F-measure: 0.72366846
E-measure (adaptive/mean/max): 0.86490267 / 0.86250071 / 0.86490267
MAE:      0.07501529
HCE:      1064.3
```

## DIS (augmented, Saturation withheld, `BINARIZE_PREDICTION` False)

Epoch 10

### TE1

```
mIoU:     0.57591806
mIoU@0.5: 0.59931468
S-measure: 0.78088988
F-measure (adaptive/mean/max): 0.67400392 / 0.70441242 / 0.72697486
Weighted F-measure: 0.64400104
E-measure (adaptive/mean/max): 0.80958457 / 0.81610408 / 0.83201849
MAE:      0.07642331
HCE:      152.3
```

### TE2

```
mIoU:     0.63287990
mIoU@0.5: 0.65254714
S-measure: 0.80626178
F-measure (adaptive/mean/max): 0.74828538 / 0.75624433 / 0.77568332
Weighted F-measure: 0.70036211
E-measure (adaptive/mean/max): 0.85859494 / 0.84943422 / 0.86310462
MAE:      0.07746231
HCE:      345.1
```

### TE3 

```
mIoU:     0.66878128
mIoU@0.5: 0.69493864
S-measure: 0.83149479
F-measure (adaptive/mean/max): 0.79114812 / 0.79627680 / 0.82052338
Weighted F-measure: 0.74292048
E-measure (adaptive/mean/max): 0.89151575 / 0.87986091 / 0.89979813
MAE:      0.07018086
HCE:      684.1
```

### TE4

```
mIoU:     0.65743722
mIoU@0.5: 0.68939667
S-measure: 0.82701869
F-measure (adaptive/mean/max): 0.79259095 / 0.78966828 / 0.81774255
Weighted F-measure: 0.74170524
E-measure (adaptive/mean/max): 0.88921035 / 0.86537201 / 0.89281277
MAE:      0.07740137
HCE:      2771.9
```

### TE1-4

```
mIoU:     0.63375412
mIoU@0.5: 0.65904928
S-measure: 0.81141629
F-measure (adaptive/mean/max): 0.75150711 / 0.76165046 / 0.78489940
Weighted F-measure: 0.70724722
E-measure (adaptive/mean/max): 0.86222641 / 0.85269281 / 0.87159778
MAE:      0.07536696
HCE:      988.4
```

### VD

```
mIoU:     0.62121244
mIoU@0.5: 0.64822217
S-measure: 0.80533408
F-measure (adaptive/mean/max): 0.74138290 / 0.75367270 / 0.77983087
Weighted F-measure: 0.69541607
E-measure (adaptive/mean/max): 0.85198511 / 0.84682984 / 0.86682379
MAE:      0.08009314
HCE:      1071.0
```

## DIS (augmented, Saturation withheld, `BINARIZE_PREDICTION` True)

Epoch 10

### TE1

```
mIoU:     0.59937543
mIoU@0.5: 0.59937543
S-measure: 0.77377369
F-measure (adaptive/mean/max): 0.72367000 / 0.72148987 / 0.72367000
Weighted F-measure: 0.66729202
E-measure (adaptive/mean/max): 0.83201727 / 0.82974376 / 0.83201727
MAE:      0.07374751
HCE:      152.0
```

### TE2

```
mIoU:     0.65260684
mIoU@0.5: 0.65260684
S-measure: 0.79383441
F-measure (adaptive/mean/max): 0.77215006 / 0.76995583 / 0.77215006
Weighted F-measure: 0.71885755
E-measure (adaptive/mean/max): 0.86285243 / 0.86045848 / 0.86285243
MAE:      0.07404107
HCE:      344.5
```

### TE3 

```
mIoU:     0.69502160
mIoU@0.5: 0.69502160
S-measure: 0.81850973
F-measure (adaptive/mean/max): 0.81671624 / 0.81438536 / 0.81671624
Weighted F-measure: 0.76733942
E-measure (adaptive/mean/max): 0.89946634 / 0.89692937 / 0.89946634
MAE:      0.06529293
HCE:      682.7
```

### TE4

```
mIoU:     0.68955716
mIoU@0.5: 0.68955716
S-measure: 0.81126395
F-measure (adaptive/mean/max): 0.81669268 / 0.81441091 / 0.81669268
Weighted F-measure: 0.77210746
E-measure (adaptive/mean/max): 0.88935612 / 0.88685864 / 0.88935612
MAE:      0.07052586
HCE:      2767.8
```

### TE1-4

```
mIoU:     0.65914024
mIoU@0.5: 0.65914024
S-measure: 0.79934544
F-measure (adaptive/mean/max): 0.78230723 / 0.78006047 / 0.78230723
Weighted F-measure: 0.73139910
E-measure (adaptive/mean/max): 0.87092304 / 0.86849755 / 0.87092304
MAE:      0.07090184
HCE:      986.7
```

### VD

```
mIoU:     0.64829108
mIoU@0.5: 0.64829108
S-measure: 0.79226968
F-measure (adaptive/mean/max): 0.77452692 / 0.77233990 / 0.77452692
Weighted F-measure: 0.72182286
E-measure (adaptive/mean/max): 0.86681814 / 0.86440869 / 0.86681814
MAE:      0.07505863
HCE:      1069.9
```

## DIS (augmented, Brightness/contrast withheld, `BINARIZE_PREDICTION` False)

Epoch 12

### TE1

```
mIoU:     0.56457864
mIoU@0.5: 0.58554595
S-measure: 0.77449781
F-measure (adaptive/mean/max): 0.67328522 / 0.69797938 / 0.71772379
Weighted F-measure: 0.63555333
E-measure (adaptive/mean/max): 0.81291662 / 0.81320671 / 0.82702432
MAE:      0.07795005
HCE:      146.4
```

### TE2 

```
mIoU:     0.63364587
mIoU@0.5: 0.65245033
S-measure: 0.80873184
F-measure (adaptive/mean/max): 0.75236590 / 0.76243350 / 0.78086945
Weighted F-measure: 0.70539786
E-measure (adaptive/mean/max): 0.86104473 / 0.85128739 / 0.86649099
MAE:      0.07594875
HCE:      331.1
```

### TE3

```
mIoU:     0.66812863
mIoU@0.5: 0.69208185
S-measure: 0.82866785
F-measure (adaptive/mean/max): 0.78949184 / 0.79819386 / 0.82078795
Weighted F-measure: 0.74427001
E-measure (adaptive/mean/max): 0.88617276 / 0.87524922 / 0.89344197
MAE:      0.07027155
HCE:      651.9
```

### TE4

```
mIoU:     0.65798042
mIoU@0.5: 0.68871759
S-measure: 0.82533236
F-measure (adaptive/mean/max): 0.79155092 / 0.78755553 / 0.81497375
Weighted F-measure: 0.74051415
E-measure (adaptive/mean/max): 0.88689582 / 0.86640304 / 0.89041794
MAE:      0.07762769
HCE:      2743.1
```

### TE1-4

```
mIoU:     0.63108338
mIoU@0.5: 0.65469892
S-measure: 0.80930746
F-measure (adaptive/mean/max): 0.75167347 / 0.76154056 / 0.78353064
Weighted F-measure: 0.70643383
E-measure (adaptive/mean/max): 0.86175748 / 0.85153658 / 0.86928901
MAE:      0.07544951
HCE:      968.1
```

### VD

```
mIoU:     0.61731638
mIoU@0.5: 0.64146804
S-measure: 0.80064860
F-measure (adaptive/mean/max): 0.74355718 / 0.75188880 / 0.77456383
Weighted F-measure: 0.69429208
E-measure (adaptive/mean/max): 0.85285242 / 0.84329244 / 0.86212435
MAE:      0.08237668
HCE:      1042.8
```

## DIS (augmented, Brightness/contrast withheld, `BINARIZE_PREDICTION` True)

Epoch 12

### TE1

```
mIoU:     0.58560460
mIoU@0.5: 0.58560460
S-measure: 0.76784537
F-measure (adaptive/mean/max): 0.71542121 / 0.71327330 / 0.71542121
Weighted F-measure: 0.65597774
E-measure (adaptive/mean/max): 0.82667752 / 0.82442487 / 0.82667752
MAE:      0.07570517
HCE:      146.2
```

### TE2 

```
mIoU:     0.65253570
mIoU@0.5: 0.65253570
S-measure: 0.79648680
F-measure (adaptive/mean/max): 0.77941986 / 0.77719723 / 0.77941986
Weighted F-measure: 0.72359808
E-measure (adaptive/mean/max): 0.86497381 / 0.86257157 / 0.86497381
MAE:      0.07288875
HCE:      330.7
```

### TE3

```
mIoU:     0.69216701
mIoU@0.5: 0.69216701
S-measure: 0.81710213
F-measure (adaptive/mean/max): 0.81819638 / 0.81585972 / 0.81819638
Weighted F-measure: 0.76652515
E-measure (adaptive/mean/max): 0.89219603 / 0.88968745 / 0.89219603
MAE:      0.06584210
HCE:      651.2
```

### TE4

```
mIoU:     0.68883451
mIoU@0.5: 0.68883450
S-measure: 0.81074265
F-measure (adaptive/mean/max): 0.81283223 / 0.81056553 / 0.81283223
Weighted F-measure: 0.76851238
E-measure (adaptive/mean/max): 0.88910311 / 0.88660661 / 0.88910311
MAE:      0.07108597
HCE:      2739.5
```

### TE1-4

```
mIoU:     0.65478547
mIoU@0.5: 0.65478547
S-measure: 0.79804424
F-measure (adaptive/mean/max): 0.78146743 / 0.77922396 / 0.78146743
Weighted F-measure: 0.72865334
E-measure (adaptive/mean/max): 0.86823762 / 0.86582263 / 0.86823762
MAE:      0.07138050
HCE:      966.9
```

### VD

```
mIoU:     0.64154157
mIoU@0.5: 0.64154158
S-measure: 0.78937775
F-measure (adaptive/mean/max): 0.77207672 / 0.76989926 / 0.77207672
Weighted F-measure: 0.71721161
E-measure (adaptive/mean/max): 0.86106477 / 0.85867779 / 0.86106477
MAE:      0.07800986
HCE:      1041.7
```

## DIS (augmented, sepia withheld, `BINARIZE_PREDICTION` False)

Epoch 8

### TE1

```
mIoU:     0.55098791
mIoU@0.5: 0.57954538
S-measure: 0.77368011
F-measure (adaptive/mean/max): 0.65376660 / 0.68907814 / 0.71676198
Weighted F-measure: 0.62189200
E-measure (adaptive/mean/max): 0.79795424 / 0.80899946 / 0.83002562
MAE:      0.08024199
HCE:      157.9
```

### TE2

```
mIoU:     0.62503740
mIoU@0.5: 0.65082558
S-measure: 0.80595472
F-measure (adaptive/mean/max): 0.74405957 / 0.75359625 / 0.77898268
Weighted F-measure: 0.69537967
E-measure (adaptive/mean/max): 0.85584076 / 0.84868810 / 0.86663250
MAE:      0.07924581
HCE:      354.5
```

### TE3

```
mIoU:     0.65789832
mIoU@0.5: 0.68942385
S-measure: 0.82960498
F-measure (adaptive/mean/max): 0.78288066 / 0.79191755 / 0.82051314
Weighted F-measure: 0.73489708
E-measure (adaptive/mean/max): 0.88488268 / 0.87430440 / 0.89866038
MAE:      0.07223813
HCE:      701.2
```

### TE4

```
mIoU:     0.64597180
mIoU@0.5: 0.68320207
S-measure: 0.82450790
F-measure (adaptive/mean/max): 0.78779772 / 0.78236718 / 0.81495571
Weighted F-measure: 0.73196908
E-measure (adaptive/mean/max): 0.88643950 / 0.86004069 / 0.89216579
MAE:      0.08001915
HCE:      2789.3
```

### TE1-4

```
mIoU:     0.61997385
mIoU@0.5: 0.65074920
S-measure: 0.80843693
F-measure (adaptive/mean/max): 0.74212614 / 0.75423978 / 0.78240932
Weighted F-measure: 0.69603446
E-measure (adaptive/mean/max): 0.85627930 / 0.84800816 / 0.87147779
MAE:      0.07793627
HCE:      1000.7
```

### VD

```
mIoU:     0.60598241
mIoU@0.5: 0.63802608
S-measure: 0.80061909
F-measure (adaptive/mean/max): 0.73298088 / 0.74316561 / 0.77260255
Weighted F-measure: 0.68258720
E-measure (adaptive/mean/max): 0.84782784 / 0.83788435 / 0.86154058
MAE:      0.08373110
HCE:      1107.2
```

## DIS (augmented, sepia withheld, `BINARIZE_PREDICTION` True)

Epoch 8

### TE1

```
mIoU:     0.57960104
mIoU@0.5: 0.57960104
S-measure: 0.76686520
F-measure (adaptive/mean/max): 0.71152921 / 0.70939651 / 0.71152921
Weighted F-measure: 0.65097926
E-measure (adaptive/mean/max): 0.83002657 / 0.82776084 / 0.83002657
MAE:      0.07671189
HCE:      157.6
```

### TE2

```
mIoU:     0.65089189
mIoU@0.5: 0.65089189
S-measure: 0.79332660
F-measure (adaptive/mean/max): 0.77439494 / 0.77219194 / 0.77439494
Weighted F-measure: 0.71975142
E-measure (adaptive/mean/max): 0.86663022 / 0.86422151 / 0.86663022
MAE:      0.07426137
HCE:      353.6
```

### TE3

```
mIoU:     0.68952936
mIoU@0.5: 0.68952936
S-measure: 0.81623516
F-measure (adaptive/mean/max): 0.81704505 / 0.81471289 / 0.81704505
Weighted F-measure: 0.76529065
E-measure (adaptive/mean/max): 0.89769344 / 0.89516339 / 0.89769344
MAE:      0.06602848
HCE:      699.8
```

### TE4

```
mIoU:     0.68337074
mIoU@0.5: 0.68337074
S-measure: 0.80806527
F-measure (adaptive/mean/max): 0.81338159 / 0.81111275 / 0.81338159
Weighted F-measure: 0.76738994
E-measure (adaptive/mean/max): 0.88943109 / 0.88693331 / 0.88943109
MAE:      0.07168683
HCE:      2786.3
```

### TE1-4

```
mIoU:     0.65084827
mIoU@0.5: 0.65084827
S-measure: 0.79612307
F-measure (adaptive/mean/max): 0.77908770 / 0.77685352 / 0.77908770
Weighted F-measure: 0.72585282
E-measure (adaptive/mean/max): 0.87094533 / 0.86851976 / 0.87094533
MAE:      0.07217214
HCE:      999.3
```

### VD

```
mIoU:     0.63810566
mIoU@0.5: 0.63810566
S-measure: 0.78797062
F-measure (adaptive/mean/max): 0.76885121 / 0.76668636 / 0.76885121
Weighted F-measure: 0.71410516
E-measure (adaptive/mean/max): 0.86124955 / 0.85886186 / 0.86124955
MAE:      0.07723606
HCE:      1105.8
```

## DIS (unaugmented, all withheld, `BINARIZE_PREDICTION` False)

Epoch 138

### TE1

```
mIoU:     0.54792091
mIoU@0.5: 0.57130924
S-measure: 0.76991335
F-measure (adaptive/mean/max): 0.65374076 / 0.68185245 / 0.70396246
Weighted F-measure: 0.61756009
E-measure (adaptive/mean/max): 0.79616261 / 0.80199665 / 0.81759027
MAE:      0.08200308
HCE:      158.9
```

### TE2

```
mIoU:     0.62763391
mIoU@0.5: 0.65151398
S-measure: 0.80728661
F-measure (adaptive/mean/max): 0.75356753 / 0.75919376 / 0.78118927
Weighted F-measure: 0.70065236
E-measure (adaptive/mean/max): 0.85969213 / 0.84775692 / 0.86570316
MAE:      0.07858933
HCE:      349.0
```

### TE3

```
mIoU:     0.65336592
mIoU@0.5: 0.68090565
S-measure: 0.82296999
F-measure (adaptive/mean/max): 0.78576563 / 0.78801176 / 0.81275090
Weighted F-measure: 0.73115301
E-measure (adaptive/mean/max): 0.88813652 / 0.87140437 / 0.89242306
MAE:      0.07329982
HCE:      688.0
```

### TE4

```
mIoU:     0.65491903
mIoU@0.5: 0.68948452
S-measure: 0.82773685
F-measure (adaptive/mean/max): 0.79247146 / 0.78861201 / 0.81885628
Weighted F-measure: 0.73953174
E-measure (adaptive/mean/max): 0.88821721 / 0.86615385 / 0.89341143
MAE:      0.07770221
HCE:      2741.2
```

### TE1-4

```
mIoU:     0.62095994
mIoU@0.5: 0.64830335
S-measure: 0.80697670
F-measure (adaptive/mean/max): 0.74638636 / 0.75441750 / 0.77912789
Weighted F-measure: 0.69722430
E-measure (adaptive/mean/max): 0.85805212 / 0.84682795 / 0.86716515
MAE:      0.07789861
HCE:      984.3
```

### VD

```
mIoU:     0.59681033
mIoU@0.5: 0.62322831
S-measure: 0.79214570
F-measure (adaptive/mean/max): 0.72996534 / 0.73895910 / 0.76399648
Weighted F-measure: 0.67644480
E-measure (adaptive/mean/max): 0.84317628 / 0.83165351 / 0.85180123
MAE:      0.08445369
HCE:      1082.5
```

## DIS (unaugmented, all withheld, `BINARIZE_PREDICTION` True)

Epoch 138

### TE1

```
mIoU:     0.57136376
mIoU@0.5: 0.57136376
S-measure: 0.76166427
F-measure (adaptive/mean/max): 0.70075075 / 0.69866015 / 0.70075075
Weighted F-measure: 0.64073668
E-measure (adaptive/mean/max): 0.81758786 / 0.81537072 / 0.81758786
MAE:      0.07939201
HCE:      158.7
```

### TE2

```
mIoU:     0.65160803
mIoU@0.5: 0.65160802
S-measure: 0.79533803
F-measure (adaptive/mean/max): 0.77916415 / 0.77694252 / 0.77916415
Weighted F-measure: 0.72317635
E-measure (adaptive/mean/max): 0.86471083 / 0.86230961 / 0.86471083
MAE:      0.07434886
HCE:      348.4
```

### TE3

```
mIoU:     0.68101519
mIoU@0.5: 0.68101519
S-measure: 0.81007742
F-measure (adaptive/mean/max): 0.81038460 / 0.80807846 / 0.81038460
Weighted F-measure: 0.75705589
E-measure (adaptive/mean/max): 0.89123499 / 0.88873016 / 0.89123499
MAE:      0.06797206
HCE:      687.1
```

### TE4

```
mIoU:     0.68962293
mIoU@0.5: 0.68962294
S-measure: 0.81232119
F-measure (adaptive/mean/max): 0.81663046 / 0.81434893 / 0.81663046
Weighted F-measure: 0.77154863
E-measure (adaptive/mean/max): 0.89185280 / 0.88934556 / 0.89185280
MAE:      0.07017416
HCE:      2738.0
```

### TE1-4

```
mIoU:     0.64840247
mIoU@0.5: 0.64840248
S-measure: 0.79485023
F-measure (adaptive/mean/max): 0.77673250 / 0.77450752 / 0.77673250
Weighted F-measure: 0.72312939
E-measure (adaptive/mean/max): 0.86634662 / 0.86393902 / 0.86634662
MAE:      0.07297177
HCE:      983.0
```

### VD

```
mIoU:     0.62331186
mIoU@0.5: 0.62331186
S-measure: 0.77917373
F-measure (adaptive/mean/max): 0.76006325 / 0.75793273 / 0.76006325
Weighted F-measure: 0.70202010
E-measure (adaptive/mean/max): 0.85128568 / 0.84893691 / 0.85128568
MAE:      0.07939217
HCE:      1082.0
```

## IS-Net Augmentation Leave-One-Out Ablation (Tabularized)

`none` = No augmentations ablated; all augmentations in play

`All` = No augmentations; the base DIS5K dataset

### Binarize = False

| Ablated augmentation | Fold  | mIoU  | mIoU@0.5 | $S_{m}$ | $F^{max}_\beta$ | $F^\omega_\beta$ | $E_\phi^m$ | MAE    | HCE    |
| :------------------: | :---- | :---- | :------- | :------ | :-------------- | :--------------- | :--------- | :----- | :----- |
|         none         | TE1   | 0.572 | 0.593    | 0.783   | 0.730           | 0.645            | 0.819      | 0.0737 | 153.8  |
|         none         | TE2   | 0.635 | 0.654    | 0.809   | 0.783           | 0.707            | 0.851      | 0.0772 | 341.8  |
|         none         | TE3   | 0.670 | 0.693    | 0.831   | 0.822           | 0.746            | 0.879      | 0.0692 | 664.3  |
|         none         | TE4   | 0.665 | 0.696    | 0.831   | 0.821           | 0.748            | 0.871      | 0.0753 | 2695.3 |
|         none         | TE1-4 | 0.635 | 0.659    | 0.813   | 0.789           | 0.711            | 0.855      | 0.0739 | 963.8  |
|         none         | VD    | 0.621 | 0.646    | 0.806   | 0.780           | 0.698            | 0.845      | 0.0808 | 1058.8 |
|     Hue rotation     | TE1   | 0.566 | 0.589    | 0.777   | 0.724           | 0.638            | 0.815      | 0.0761 | 152.5  |
|     Hue rotation     | TE2   | 0.635 | 0.656    | 0.809   | 0.787           | 0.708            | 0.850      | 0.0769 | 343.7  |
|     Hue rotation     | TE3   | 0.661 | 0.685    | 0.829   | 0.819           | 0.741            | 0.874      | 0.0688 | 670.2  |
|     Hue rotation     | TE4   | 0.655 | 0.686    | 0.826   | 0.819           | 0.743            | 0.864      | 0.0765 | 2749.7 |
|     Hue rotation     | TE1-4 | 0.629 | 0.654    | 0.810   | 0.787           | 0.707            | 0.851      | 0.0746 | 979.0  |
|     Hue rotation     | VD    | 0.618 | 0.644    | 0.806   | 0.782           | 0.698            | 0.844      | 0.0798 | 1065.9 |
|      Saturation      | TE1   | 0.576 | 0.599    | 0.781   | 0.727           | 0.644            | 0.816      | 0.0764 | 152.3  |
|      Saturation      | TE2   | 0.633 | 0.653    | 0.806   | 0.776           | 0.700            | 0.849      | 0.0775 | 345.1  |
|      Saturation      | TE3   | 0.669 | 0.695    | 0.831   | 0.821           | 0.743            | 0.880      | 0.0702 | 684.1  |
|      Saturation      | TE4   | 0.657 | 0.689    | 0.827   | 0.818           | 0.742            | 0.865      | 0.0774 | 2771.9 |
|      Saturation      | TE1-4 | 0.634 | 0.659    | 0.811   | 0.785           | 0.707            | 0.853      | 0.0754 | 988.4  |
|      Saturation      | VD    | 0.621 | 0.648    | 0.805   | 0.780           | 0.695            | 0.847      | 0.0801 | 1071.0 |
| Brightness/contrast  | TE1   | 0.565 | 0.586    | 0.774   | 0.718           | 0.636            | 0.813      | 0.0780 | 146.4  |
| Brightness/contrast  | TE2   | 0.634 | 0.652    | 0.809   | 0.781           | 0.705            | 0.851      | 0.0759 | 331.1  |
| Brightness/contrast  | TE3   | 0.668 | 0.692    | 0.829   | 0.821           | 0.744            | 0.875      | 0.0703 | 651.9  |
| Brightness/contrast  | TE4   | 0.658 | 0.689    | 0.825   | 0.815           | 0.741            | 0.866      | 0.0776 | 2743.1 |
| Brightness/contrast  | TE1-4 | 0.631 | 0.655    | 0.809   | 0.784           | 0.706            | 0.852      | 0.0754 | 968.1  |
| Brightness/contrast  | VD    | 0.617 | 0.641    | 0.801   | 0.775           | 0.694            | 0.843      | 0.0824 | 1042.8 |
|        Sepia         | TE1   | 0.551 | 0.580    | 0.774   | 0.717           | 0.622            | 0.809      | 0.0802 | 157.9  |
|        Sepia         | TE2   | 0.625 | 0.651    | 0.806   | 0.779           | 0.695            | 0.849      | 0.0792 | 354.5  |
|        Sepia         | TE3   | 0.658 | 0.689    | 0.830   | 0.821           | 0.735            | 0.874      | 0.0722 | 701.2  |
|        Sepia         | TE4   | 0.646 | 0.683    | 0.825   | 0.815           | 0.732            | 0.860      | 0.0800 | 2789.3 |
|        Sepia         | TE1-4 | 0.620 | 0.651    | 0.808   | 0.782           | 0.696            | 0.848      | 0.0779 | 1000.7 |
|        Sepia         | VD    | 0.606 | 0.638    | 0.801   | 0.773           | 0.683            | 0.838      | 0.0837 | 1107.2 |
|         All          | TE1   | 0.548 | 0.571    | 0.770   | 0.704           | 0.618            | 0.802      | 0.0820 | 158.9  |
|         All          | TE2   | 0.628 | 0.652    | 0.807   | 0.781           | 0.701            | 0.848      | 0.0786 | 349.0  |
|         All          | TE3   | 0.653 | 0.681    | 0.823   | 0.813           | 0.731            | 0.871      | 0.0733 | 688.0  |
|         All          | TE4   | 0.655 | 0.689    | 0.828   | 0.819           | 0.740            | 0.866      | 0.0777 | 2741.2 |
|         All          | TE1-4 | 0.621 | 0.648    | 0.807   | 0.779           | 0.697            | 0.847      | 0.0779 | 984.3  |
|         All          | VD    | 0.597 | 0.623    | 0.792   | 0.764           | 0.676            | 0.832      | 0.0845 | 1082.5 |

### Binarize = True 

Binarizing the output aids usability, but removes subtlety that mIoU@ exposes, hence its exclusion. 

| Ablated augmentation | Fold  | mIoU  | $S_{m}$ | $F^{max}_\beta$ | $F^\omega_\beta$ | $E_\phi^m$ | MAE    | HCE    |
| :------------------: | :---- | :---- | :------ | :-------------- | :--------------- | :--------- | :----- | :----- |
|         none         | TE1   | 0.593 | 0.774   | 0.727           | 0.666            | 0.832      | 0.0714 | 153.3  |
|         none         | TE2   | 0.654 | 0.797   | 0.781           | 0.725            | 0.862      | 0.0740 | 340.9  |
|         none         | TE3   | 0.693 | 0.818   | 0.819           | 0.768            | 0.893      | 0.0649 | 662.6  |
|         none         | TE4   | 0.696 | 0.817   | 0.820           | 0.777            | 0.892      | 0.0688 | 2691.3 |
|         none         | TE1-4 | 0.659 | 0.801   | 0.787           | 0.734            | 0.870      | 0.0697 | 962.0  |
|         none         | VD    | 0.646 | 0.794   | 0.777           | 0.723            | 0.861      | 0.0763 | 1057.4 |
|     Hue rotation     | TE1   | 0.589 | 0.771   | 0.722           | 0.662            | 0.829      | 0.0734 | 152.3  |
|     Hue rotation     | TE2   | 0.656 | 0.797   | 0.784           | 0.728            | 0.862      | 0.0734 | 343.0  |
|     Hue rotation     | TE3   | 0.685 | 0.815   | 0.818           | 0.764            | 0.889      | 0.0642 | 669.4  |
|     Hue rotation     | TE4   | 0.686 | 0.810   | 0.818           | 0.772            | 0.887      | 0.0699 | 2743.9 |
|     Hue rotation     | TE1-4 | 0.654 | 0.798   | 0.786           | 0.731            | 0.867      | 0.0702 | 977.2  |
|     Hue rotation     | VD    | 0.644 | 0.792   | 0.779           | 0.724            | 0.863      | 0.0750 | 1064.3 |
|      Saturation      | TE1   | 0.599 | 0.774   | 0.724           | 0.667            | 0.830      | 0.0737 | 152.0  |
|      Saturation      | TE2   | 0.653 | 0.794   | 0.772           | 0.719            | 0.860      | 0.0740 | 344.5  |
|      Saturation      | TE3   | 0.695 | 0.819   | 0.817           | 0.767            | 0.897      | 0.0653 | 682.7  |
|      Saturation      | TE4   | 0.690 | 0.811   | 0.817           | 0.772            | 0.887      | 0.0705 | 2767.8 |
|      Saturation      | TE1-4 | 0.659 | 0.799   | 0.782           | 0.731            | 0.868      | 0.0709 | 986.7  |
|      Saturation      | VD    | 0.648 | 0.792   | 0.775           | 0.722            | 0.864      | 0.0751 | 1069.9 |
| Brightness/contrast  | TE1   | 0.586 | 0.768   | 0.715           | 0.656            | 0.824      | 0.0757 | 146.2  |
| Brightness/contrast  | TE2   | 0.652 | 0.796   | 0.779           | 0.724            | 0.863      | 0.0729 | 330.7  |
| Brightness/contrast  | TE3   | 0.692 | 0.817   | 0.818           | 0.767            | 0.890      | 0.0658 | 651.2  |
| Brightness/contrast  | TE4   | 0.689 | 0.811   | 0.813           | 0.769            | 0.887      | 0.0711 | 2739.5 |
| Brightness/contrast  | TE1-4 | 0.654 | 0.798   | 0.781           | 0.729            | 0.866      | 0.0714 | 966.9  |
| Brightness/contrast  | VD    | 0.641 | 0.789   | 0.772           | 0.717            | 0.861      | 0.0780 | 1041.7 |
|        Sepia         | TE1   | 0.580 | 0.767   | 0.712           | 0.651            | 0.828      | 0.0767 | 157.6  |
|        Sepia         | TE2   | 0.651 | 0.793   | 0.774           | 0.720            | 0.864      | 0.0743 | 353.6  |
|        Sepia         | TE3   | 0.689 | 0.816   | 0.817           | 0.765            | 0.895      | 0.0660 | 699.8  |
|        Sepia         | TE4   | 0.683 | 0.808   | 0.813           | 0.767            | 0.887      | 0.0717 | 2786.3 |
|        Sepia         | TE1-4 | 0.651 | 0.796   | 0.779           | 0.726            | 0.869      | 0.0721 | 999.3  |
|        Sepia         | VD    | 0.638 | 0.788   | 0.769           | 0.714            | 0.859      | 0.0772 | 1105.8 |
|         All          | TE1   | 0.571 | 0.762   | 0.701           | 0.641            | 0.815      | 0.0794 | 158.7  |
|         All          | TE2   | 0.652 | 0.795   | 0.779           | 0.723            | 0.862      | 0.0743 | 348.4  |
|         All          | TE3   | 0.681 | 0.810   | 0.810           | 0.757            | 0.889      | 0.0680 | 687.1  |
|         All          | TE4   | 0.690 | 0.812   | 0.817           | 0.772            | 0.889      | 0.0702 | 2738.0 |
|         All          | TE1-4 | 0.648 | 0.795   | 0.777           | 0.723            | 0.864      | 0.0730 | 983.0  |
|         All          | VD    | 0.623 | 0.779   | 0.760           | 0.702            | 0.849      | 0.0794 | 1082.0 |

## Inference Performance (GTX 1650 Ti)

Setup:
```
PyTorch: 2.10.0+cu130; CUDA runtime: 13.0
Device: cuda; precision: FP32
GPU: NVIDIA GeForce GTX 1650 Ti
TF32: matmul=False, cuDNN=True
Checkpoint: /home/samuel/code_projects/Python_Code/sparse_boundary_segmenter/DIS/saved_models/IS-Net-Skin/isnet.pth
```

Technically, this is testing on real samples, but dummy tensors will work just as well for this 
architecture, as it does not utilize sparsity. Timing includes the complete IS-Net forward pass and 
device synchronization. Image decoding, preprocessing, transfers, mask postprocessing, and warm-up 
are excluded. Compilation is included in the reported warm-up duration. Memory is process-local 
PyTorch allocator usage, including model weights, inputs, outputs, and compiled graph pools. 
Reserved memory includes cached blocks from warm-up; CUDA context and external allocations are 
excluded.

### Eager execution

```
eager
  images:          2,000
  warm-up:         4.501 s
  model total:     268.935 s
  mean latency:    134.467 ms/image
  median latency:  134.449 ms/image
  p95 latency:     135.212 ms/image
  throughput:      7.437 images/s
  warm-up peak allocated: 3404.2 MiB
  warm-up peak reserved:  3446.0 MiB
  inference peak allocated: 921.9 MiB
  inference peak reserved:  984.0 MiB
```

### Compiled

Compiled speedup: 0.911x

```
compiled
  images:          2,000
  warm-up:         53.885 s
  model total:     295.099 s
  mean latency:    147.550 ms/image
  median latency:  148.023 ms/image
  p95 latency:     149.194 ms/image
  throughput:      6.777 images/s
  warm-up peak allocated: 2817.2 MiB
  warm-up peak reserved:  2840.0 MiB
  inference peak allocated: 678.5 MiB
  inference peak reserved:  1132.0 MiB
```

## Inference Performance (RTX 3060)

### Eager

```
eager
  images:          2,000
  warm-up:         2.990 s
  model total:     105.932 s
  mean latency:    52.966 ms/image
  median latency:  52.445 ms/image
  p95 latency:     54.825 ms/image
  throughput:      18.880 images/s
  warm-up peak allocated: 8844.9 MiB
  warm-up peak reserved:  8900.0 MiB
  inference peak allocated: 921.9 MiB
  inference peak reserved:  974.0 MiB
```

### Compiled

Compiled speedup: 0.982x

```
compiled
  images:          2,000
  warm-up:         48.022 s
  model total:     107.899 s
  mean latency:    53.949 ms/image
  median latency:  53.368 ms/image
  p95 latency:     56.667 ms/image
  throughput:      18.536 images/s
  warm-up peak allocated: 8942.2 MiB
  warm-up peak reserved:  8960.0 MiB
  inference peak allocated: 564.5 MiB
  inference peak reserved:  816.0 MiB

```

## Skin Region Segmentation

### Augmented, binarized

#### Skin VD

Epoch 9
```
mIoU:     0.90057519
mIoU@0.5: 0.90197170
S-measure: 0.94172025
F-measure (adaptive/mean/max): 0.93734551 / 0.93441432 / 0.93734551
Weighted F-measure: 0.92678168
E-measure (adaptive/mean/max): 0.97383989 / 0.97101239 / 0.97383989
MAE:      0.01094579
HCE:      805.2
```

#### Skin Eval

Epoch 9
```
mIoU:     0.89814027
mIoU@0.5: 0.89907700
S-measure: 0.92738360
F-measure (adaptive/mean/max): 0.93647152 / 0.93373044 / 0.93647152
Weighted F-measure: 0.92385106
E-measure (adaptive/mean/max): 0.96853038 / 0.96572362 / 0.96853038
MAE:      0.01539589
HCE:      387.3
```

### Augmented, *not* binarized

#### Skin VD

Epoch 9
```
mIoU:     0.88805533
mIoU@0.5: 0.90202776
S-measure: 0.94445398
F-measure (adaptive/mean/max): 0.90319452 / 0.92641389 / 0.95129113
Weighted F-measure: 0.91719038
E-measure (adaptive/mean/max): 0.95789557 / 0.96642039 / 0.97706058
MAE:      0.01280584
HCE:      802.2
```

#### Skin Eval

Epoch 9
```
mIoU:     0.88622680
mIoU@0.5: 0.89913836
S-measure: 0.93102588
F-measure (adaptive/mean/max): 0.86414126 / 0.92578322 / 0.94646654
Weighted F-measure: 0.91575213
E-measure (adaptive/mean/max): 0.92550852 / 0.96095458 / 0.96898661
MAE:      0.01734160
HCE:      385.9
```

# Skin Region Segmentation

Results of other models and methods

202 samples.

```
BirefNet mIoU:                      0.95184959
U2Net mIoU:                         0.92383888
U2NetP mIoU:                        0.84934647
StraightU2Net mIoU:                 0.80920242
DLMV mIoU:                          0.66367583
Google mIoU:                        0.53137150
ICM mIoU:                           0.60180727
Diagonal Elliptical YCbCr mIoU:     0.57791418
Elliptical YCbCr mIoU:              0.50433063
YCbCr mIoU:                         0.49842273
HSV + YCbCr mIoU:                   0.52527394
HSV mIoU:                           0.50358036
Face mIoU:                          0.31904811
--------------------
BirefNet mIoU@0.5:                  0.96454159
U2Net mIoU@0.5:                     0.93718287
U2NetP mIoU@0.5:                    0.86113284
StraightU2Net mIoU@0.5:             0.82269957
DLMV mIoU@0.5:                      0.66835678
Google mIoU@0.5:                    0.53149648
ICM mIoU@0.5:                       0.60397306
Diagonal Elliptical YCbCr mIoU@0.5: 0.57961576
Elliptical YCbCr mIoU@0.5:          0.50598043
YCbCr mIoU@0.5:                     0.49971635
HSV + YCbCr mIoU@0.5:               0.52688277
HSV mIoU@0.5:                       0.50590421
Face mIoU@0.5:                      0.32043574
--------------------
BirefNet MAE:                       0.00417518
U2Net MAE:                          0.00776809
U2NetP MAE:                         0.02517721
StraightU2Net MAE:                  0.02686428
DLMV MAE:                           0.05326975
Google MAE:                         0.13702014
ICM MAE:                            0.12207519
Diagonal Elliptical YCbCr MAE:      0.14095869
Elliptical YCbCr MAE:               0.15886681
YCbCr MAE:                          0.21378490
HSV + YCbCr MAE:                    0.16078432
HSV MAE:                            0.17568470
Face MAE:                           0.28348566
--------------------
BirefNet HCE:                       408.3
U2Net HCE:                          483.2
U2NetP HCE:                         710.2
StraightU2Net HCE:                  1002.3
DLMV HCE:                           559.8
Google HCE:                         1436.9
ICM HCE:                            8044.2
Diagonal Elliptical YCbCr HCE:      9580.2
Elliptical YCbCr HCE:               7912.8
YCbCr HCE:                          7278.2
HSV + YCbCr HCE:                    9167.4
HSV HCE:                            9537.3
Face HCE:                           12207.0

num_pixels = 2,887,962,255
Time: 9301.61s
```

# DIS Size/Resize Error

Set: DIS-VD

## 32

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         32
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.64319426
MAE (per pixel):     0.06918271
Changed pixel rate:  0.05488505
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.61307346
MAE (per pixel):     0.07611722
Changed pixel rate:  0.06114579
```

## 64

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         64
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.75796166
MAE (per pixel):     0.04526528
Changed pixel rate:  0.03393426
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.73240321
MAE (per pixel):     0.05021712
Changed pixel rate:  0.03808359
```

## 128

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         128
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.85236000
MAE (per pixel):     0.02758556
Changed pixel rate:  0.01928096
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.83434715
MAE (per pixel):     0.03102617
Changed pixel rate:  0.02193869
```

## 256

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         256
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.92062684
mIoU@0.5:            0.92062684
MAE (per pixel):     0.01574574
Changed pixel rate:  0.00989338
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.90843213
mIoU@0.5:            0.90843213
MAE (per pixel):     0.01793041
Changed pixel rate:  0.01150786
```

## 512

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         512
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.96324597
MAE (per pixel):     0.00851246
Changed pixel rate:  0.00445669
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.95648427
MAE (per pixel):     0.00978286
Changed pixel rate:  0.00531518
```

## 1024

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         1024
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.98693320
MAE (per pixel):     0.00447812
Changed pixel rate:  0.00154257
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.98364641
MAE (per pixel):     0.00509736
Changed pixel rate:  0.00195856
```

## 1280

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         1280
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.99168164
MAE (per pixel):     0.00366840
Changed pixel rate:  0.00096818
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.98890664
MAE (per pixel):     0.00419682
Changed pixel rate:  0.00129698
```

## 1536

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         1536
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.99495626
MAE (per pixel):     0.00305678
Changed pixel rate:  0.00058365
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.99247888
MAE (per pixel):     0.00356658
Changed pixel rate:  0.00086306
```

## 1728

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         1728
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.99659583
MAE (per pixel):     0.00279081
Changed pixel rate:  0.00039609
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.99452499
MAE (per pixel):     0.00317975
Changed pixel rate:  0.00062962
```

## 2048

```
Resize Error (GT mask -> preprocess -> inverse -> original size)
Dataset:             /home/samuel/ai_data/DIS5K/DIS-VD/gt
Samples evaluated:   470
Target size:         2048
--------------------
Method: reshape square (direct WxH -> target x target)
mIoU:                0.99833480
MAE (per pixel):     0.00230674
Changed pixel rate:  0.00019819
--------------------
Method: resize + pad square (aspect-preserving + right/bottom pad)
mIoU:                0.99725550
MAE (per pixel):     0.00256527
Changed pixel rate:  0.00032424
```

# Summary Statistics

## Skin Region Segmentation

```
Total time: 211.23s

Max Hue Bin: 248,635,530
Max Saturation Bin: 19,405,731
Max Value Bin: 19,422,266
Pixel count: 9,030,375,609.0 (9.03E+09)
Mean pixels per image: 6,605,980.69
Average positive region: 77.46651840209961
```

## DIS5K

```
Total time: 816.42s

Max Hue Bin: 578,125,944
Max Saturation Bin: 438,866,972
Max Value Bin: 146,219,715
Pixel count: 48,427,323,351.0 (4.84E+10)
Mean pixels per image: 8,853,258.38
Average positive region: 93.66185474395752
```
