"""Benchmark canonical ONNX precision variants with separate memory and latency passes."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from .paths import PROJECT_ROOT

MODES = ('cpu-fp32', 'cuda-fp32', 'trt-fp32', 'trt-mixed', 'cuda-fp16', 'trt-fp16')
DEFAULT_RUNTIME = PROJECT_ROOT / 'analysis/onnx_cpu_cuda_trt_sweep/ort_gpu'
DEFAULT_OUTPUT = PROJECT_ROOT / 'analysis/onnx_precision_sweep'


def checksum(path: Path) -> str:
    """Hash an artifact.

    :param path: Artifact path.
    """
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def save_json(path: Path, value: Any) -> None:
    """Save structured provenance or results.

    :param path: Destination.
    :param value: Serializable value.
    """
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def preparation_matches(existing: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Accept legacy whole-file fingerprints only when all other preparation inputs match.

    :param existing: Saved preparation provenance.
    :param expected: Current provenance.
    """
    if existing.get('preparation_fingerprint_version', 1) >= 2:
        return existing == expected
    ignored = {'preparation_code_sha256', 'preparation_fingerprint_version'}
    return ({key: value for key, value in existing.items() if key not in ignored}
            == {key: value for key, value in expected.items() if key not in ignored})


def prepare(args: argparse.Namespace) -> None:
    """Export cached Swin FP32, fold geometry, and convert a separate FP16 graph.

    :param args: Parsed command options.
    """
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from export_onnx import load_model
    from .runtime_onnx import fold_static_data, lower_nonoverlapping_fold
    from .runtime_optimization import specialize
    from .precision_conversion import convert_full_fp16

    class FixedKLogits(torch.nn.Module):
        def __init__(self, model: torch.nn.Module, tiles: int) -> None:
            super().__init__()
            self.model = model
            self.tiles = tiles

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return self.model(image, primary_tiles=self.tiles)['logits']

    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = checksum(args.checkpoint)
    model = load_model(args.checkpoint).cpu().eval()
    size = model.config.image_size
    provenance = {
        'checkpoint': str(args.checkpoint), 'checkpoint_sha256': checkpoint_hash,
        'image_size': size, 'seed': args.seed, 'attention': 'cached',
        'exporter': 'optimized Swin export plus bounded geometry folding and Col2Im lowering',
        'torch': torch.__version__, 'onnxruntime': ort.__version__,
        'preparation_fingerprint_version': 3,
        'precision_conversion_code_sha256': checksum(
            Path(convert_full_fp16.__code__.co_filename)),
        'preparation_code_sha256': hashlib.sha256(
            inspect.getsource(prepare).encode()).hexdigest(),
        'swin_code_sha256': checksum(Path(specialize.__code__.co_filename)),
        'folding_code_sha256': checksum(Path(fold_static_data.__code__.co_filename)),
    }
    image = np.random.default_rng(args.seed).standard_normal((1, 3, size, size), dtype=np.float32)
    provenance['image_data_sha256'] = hashlib.sha256(image.tobytes()).hexdigest()
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        previous_provenance = json.loads(manifest_path.read_text())
        if not preparation_matches(previous_provenance, provenance):
            if previous_provenance.get('preparation_fingerprint_version', 1) < 3:
                raise ValueError('Existing FP16 conversion needs repair; run --stage repair-fp16')
            raise ValueError('Preparation settings changed; choose a new --output-dir')
        if previous_provenance.get('preparation_fingerprint_version', 1) < 2:
            legacy_path = root / 'manifest.pre_memory.json'
            if not legacy_path.exists():
                save_json(legacy_path, previous_provenance)
    save_json(manifest_path, provenance)
    np.save(root / 'image.npy', image)
    for tiles in args.k:
        if tiles > model.tile_grid_size ** 2:
            raise ValueError(f'K={tiles} exceeds model tile count')
        directory = root / f'models/k{tiles}'
        metadata_path = directory / 'manifest.json'
        if metadata_path.exists():
            previous = json.loads(metadata_path.read_text())
            if previous['checkpoint_sha256'] != checkpoint_hash or previous['k'] != tiles:
                raise ValueError(f'Wrong prepared checkpoint or budget in {directory}')
            for key in ('fp32', 'fp16', 'reference'):
                if checksum(directory / previous[key]['file']) != previous[key]['sha256']:
                    raise ValueError(f'Modified prepared artifact in {directory}')
            print(f'K={tiles}: verified existing prepared models', flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            reference = model(torch.from_numpy(image), primary_tiles=tiles)['logits'].numpy()
        if not np.isfinite(reference).all():
            raise ValueError('Canonical FP32 reference produced nonfinite logits')
        np.save(directory / 'reference.npy', reference)
        specialized = load_model(args.checkpoint).cpu().eval()
        specialize(specialized, 'cached', size)
        wrapper = FixedKLogits(specialized, tiles).eval()
        with torch.inference_mode():
            cached_reference = wrapper(torch.from_numpy(image)).numpy()
        if not np.isfinite(cached_reference).all():
            raise ValueError('Cached Swin FP32 reference produced nonfinite logits')
        np.testing.assert_allclose(cached_reference, reference, rtol=1e-3, atol=1e-3)
        raw_path = directory / 'raw_fp32.onnx'
        print(f'K={tiles}: exporting cached Swin FP32 and folding geometry', flush=True)
        torch.onnx.export(wrapper, (torch.from_numpy(image),), str(raw_path),
                          input_names=['image'], output_names=['logits'], opset_version=21,
                          dynamo=True, optimize=True, external_data=False)
        geometry_path = directory / 'geometry.onnx'
        onnx.save(fold_static_data(onnx.load(raw_path)), geometry_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        basic_path = directory / 'basic.onnx'
        options.optimized_model_filepath = str(basic_path)
        session = ort.InferenceSession(str(geometry_path), sess_options=options,
                                       providers=['CPUExecutionProvider'])
        del session
        graph = lower_nonoverlapping_fold(onnx.load(basic_path))
        onnx.checker.check_model(graph, full_check=True)
        fp32_path = directory / 'fp32.onnx'
        onnx.save(graph, fp32_path)
        print(f'K={tiles}: converting full FP16 graph, including input/output', flush=True)
        half_graph, policy = convert_full_fp16(onnx.load(geometry_path))
        fp16_path = directory / 'fp16_stash.onnx'
        onnx.save(half_graph, fp16_path)
        metadata = {
            'k': tiles, 'checkpoint_sha256': provenance['checkpoint_sha256'],
            'fp16_conversion': policy,
            'fp16_source': {'file': geometry_path.name, 'sha256': checksum(geometry_path)},
            'fp16_initializer_dtypes': policy['initializer_dtypes'],
        }
        for key, path in (('fp32', fp32_path), ('fp16', fp16_path),
                          ('reference', directory / 'reference.npy')):
            metadata[key] = {'file': path.name, 'sha256': checksum(path)}
        save_json(metadata_path, metadata)
        print(f'K={tiles}: prepared FP32 and FP16 graphs', flush=True)
        del specialized, wrapper, graph, half_graph
        gc.collect()
    if checksum(args.checkpoint) != provenance['checkpoint_sha256']:
        raise RuntimeError('Checkpoint changed during preparation; use a stable checkpoint')


def repair_fp16(args: argparse.Namespace) -> None:
    """Reconvert saved geometry graphs without re-exporting or overwriting failed artifacts.

    :param args: Parsed options pointing to existing prepared precision artifacts.
    """
    import onnx
    import onnxruntime as ort
    import torch

    from .precision_conversion import FP16_POLICY_VERSION, convert_full_fp16
    from .runtime_onnx import fold_static_data
    from .runtime_optimization import specialize

    root = args.output_dir
    provenance_path = root / 'manifest.json'
    provenance = json.loads(provenance_path.read_text())
    checks = {
        'checkpoint_sha256': checksum(args.checkpoint), 'torch': torch.__version__,
        'onnxruntime': ort.__version__,
        'swin_code_sha256': checksum(Path(specialize.__code__.co_filename)),
        'folding_code_sha256': checksum(Path(fold_static_data.__code__.co_filename)),
    }
    for key, value in checks.items():
        if provenance.get(key) != value:
            raise ValueError(f'Preparation input changed ({key}); use a new --output-dir')
    for tiles in args.k:
        directory = root / f'models/k{tiles}'
        metadata_path = directory / 'manifest.json'
        if not metadata_path.is_file():
            print(f'K={tiles}: incomplete preparation; '
                  'run --stage prepare after repair', flush=True)
            continue
        metadata = json.loads(metadata_path.read_text())
        if (metadata['checkpoint_sha256'] != provenance['checkpoint_sha256']
                or metadata['k'] != tiles):
            raise ValueError(f'Prepared checkpoint/budget mismatch: {directory}')
        for key in ('fp32', 'reference', 'fp16'):
            if checksum(directory / metadata[key]['file']) != metadata[key]['sha256']:
                raise ValueError(f'Modified prepared {key} artifact: {directory}')
        if metadata.get('fp16_conversion', {}).get('version', 1) >= FP16_POLICY_VERSION:
            print(f'K={tiles}: corrected FP16 graph already verified', flush=True)
            continue
        geometry_path = directory / 'geometry.onnx'
        graph, policy = convert_full_fp16(onnx.load(geometry_path))
        destination = directory / 'fp16_stash.onnx'
        temporary = directory / 'fp16_stash.onnx.tmp'
        onnx.save(graph, temporary)
        temporary.replace(destination)
        backup_path = directory / 'manifest.pre_fp16_stash.json'
        if not backup_path.exists():
            save_json(backup_path, metadata)
        metadata['fp16'] = {'file': destination.name, 'sha256': checksum(destination)}
        metadata['fp16_conversion'] = policy
        metadata['fp16_source'] = {'file': geometry_path.name, 'sha256': checksum(geometry_path)}
        metadata['fp16_initializer_dtypes'] = policy['initializer_dtypes']
        save_json(metadata_path, metadata)
        print(f'K={tiles}: repaired FP16 normalization accumulation; FP32 unchanged', flush=True)
    all_current = all(
        json.loads(path.read_text()).get('fp16_conversion', {}).get('version', 1)
        >= FP16_POLICY_VERSION for path in (root / 'models').glob('k*/manifest.json'))
    if all_current:
        backup_path = root / 'manifest.pre_fp16_stash.json'
        if not backup_path.exists():
            save_json(backup_path, provenance)
        provenance.update(
            preparation_fingerprint_version=3,
            preparation_code_sha256=hashlib.sha256(inspect.getsource(prepare).encode()).hexdigest(),
            precision_conversion_code_sha256=checksum(Path(convert_full_fp16.__code__.co_filename)),
        )
        save_json(provenance_path, provenance)


def differences(actual: Any, expected: Any, rtol: float, atol: float) -> dict[str, Any]:
    """Evaluate reduced-precision logits against the canonical FP32 result.

    :param actual: Runtime logits.
    :param expected: Eager FP32 logits.
    :param rtol: Relative equivalence tolerance.
    :param atol: Absolute equivalence tolerance.
    """
    import numpy as np
    import torch

    actual = actual.astype(np.float32)
    if actual.shape != expected.shape:
        raise ValueError(f'Output shape mismatch: {actual.shape} versus {expected.shape}')
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    result = {'finite': finite, 'nonfinite_logits': int(np.count_nonzero(~np.isfinite(actual))),
              'rtol': rtol, 'atol': atol, 'fp32_allclose': False}
    if not finite:
        return result
    error = np.abs(actual - expected)
    probability = torch.from_numpy(actual).sigmoid().numpy()
    reference_probability = torch.from_numpy(expected).sigmoid().numpy()
    result.update(
        fp32_allclose=bool(np.allclose(actual, expected, rtol=rtol, atol=atol)),
        max_abs_logit_error=float(error.max()), mean_abs_logit_error=float(error.mean()),
        max_abs_probability_error=float(np.abs(probability - reference_probability).max()),
        mean_abs_probability_error=float(np.abs(probability - reference_probability).mean()),
        binary_disagreement=float(np.mean((actual > 0) != (expected > 0))),
    )
    return result


def benchmark(args: argparse.Namespace) -> None:
    """Measure one ONNX configuration, separating memory sampling from latency.

    :param args: Parsed options; exactly one mode and K are required.
    """
    import numpy as np
    import onnxruntime as ort
    import torch

    from .memory_monitor import ProcessMemorySampler
    from .quantize_static import benchmark_session
    from .runtime_onnx import preload_libraries

    tiles, mode = args.k[0], args.mode[0]
    cpu = mode == 'cpu-fp32'
    full_half = mode in ('cuda-fp16', 'trt-fp16')
    tensor_rt = mode.startswith('trt-')
    graph_key = 'fp16' if full_half else 'fp32'
    required = ('CPUExecutionProvider' if cpu else 'TensorrtExecutionProvider' if tensor_rt
                else 'CUDAExecutionProvider')
    model_directory = args.output_dir / f'models/k{tiles}'
    metadata = json.loads((model_directory / 'manifest.json').read_text())
    if full_half and metadata.get('fp16_conversion', {}).get('version', 1) < 2:
        raise ValueError('Legacy FP16 normalization conversion; run --stage repair-fp16 first')
    provenance = json.loads((args.output_dir / 'manifest.json').read_text())
    if metadata['checkpoint_sha256'] != provenance['checkpoint_sha256']:
        raise ValueError('Prepared checkpoint provenance mismatch')
    model_path = model_directory / metadata[graph_key]['file']
    reference_path = model_directory / metadata['reference']['file']
    for key, artifact in ((graph_key, model_path), ('reference', reference_path)):
        if checksum(artifact) != metadata[key]['sha256']:
            raise ValueError(f'Modified prepared artifact: {artifact}')
    directory = args.run_dir / f'k{tiles}_{mode}'
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / 'report.json'
    report: dict[str, Any] = {
        'k': tiles, 'mode': mode, 'graph_dtype': graph_key,
        'input_dtype': 'float16' if full_half else 'float32',
        'model': str(model_path), 'model_sha256': metadata[graph_key]['sha256'],
        'provenance': provenance,
        'conversion': metadata.get('fp16_conversion') if full_half else None,
        'onnxruntime': ort.__version__, 'threads': args.threads,
        'warmup': args.warmup, 'iterations': args.iterations,
        'timing_convention': 'host I/O; preparation/build/profiling/memory sampling excluded',
        'memory_enabled': args.memory, 'memory_iterations': args.memory_iterations,
        'cold_cache': args.cold_cache, 'status': 'initializing',
    }
    save_json(path, report)
    session = None
    sampler = None
    try:
        if args.memory:
            sampler = ProcessMemorySampler(directory, gpu=not cpu,
                                           interval_ms=args.memory_interval_ms)
            sampler.start()
            sampler.phase('setup')
        if not cpu:
            preload_libraries(tensor_rt=tensor_rt)
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable; run with host GPU access')
            report['device'] = torch.cuda.get_device_name(0)
        else:
            report['device'] = 'CPU'
        if required not in ort.get_available_providers():
            raise RuntimeError(f'{required} unavailable in ORT {ort.__version__}; check --ort-root')
        image = np.load(args.output_dir / 'image.npy', allow_pickle=False)
        if hashlib.sha256(image.tobytes()).hexdigest() != provenance['image_data_sha256']:
            raise ValueError('Prepared input hash mismatch')
        image = np.ascontiguousarray(image, dtype=np.float16 if full_half else np.float32)
        reference = np.load(reference_path, allow_pickle=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_profiling = True
        options.profile_file_prefix = str(directory / 'profile')
        # cuDNN FE's use_tf32=0 filter also vetoes FP16 execution-plan classes.
        providers: list[Any] = ['CPUExecutionProvider'] if cpu else [
            ('CUDAExecutionProvider', {'use_tf32': '1' if full_half else '0'}),
            'CPUExecutionProvider']
        if tensor_rt:
            import tensorrt as trt

            report['tensorrt'] = trt.__version__
            version_key = f'ort{ort.__version__}_trt{trt.__version__}'
            engine_key = f'k{tiles}_{mode}_{metadata[graph_key]["sha256"][:16]}'
            if args.cold_cache:
                engine_dir = directory / 'engines'
                timing_dir = directory / 'timing_cache'
            else:
                engine_dir = args.output_dir / 'engines' / version_key / (
                    engine_key + f'_ws{args.workspace_mb}')
                timing_dir = args.output_dir / 'timing_cache' / version_key / mode
            engine_dir.mkdir(parents=True, exist_ok=True)
            timing_dir.mkdir(parents=True, exist_ok=True)
            report['engine_cache'] = str(engine_dir)
            report['timing_cache'] = str(timing_dir)
            report['cached_engines_before'] = [str(item) for item in engine_dir.glob('*.engine')]
            report['setup_kind'] = ('cold_engine_build' if args.cold_cache else
                                    'cached_or_partial_build' if report['cached_engines_before']
                                    else 'engine_build')
            providers.insert(0, ('TensorrtExecutionProvider', {
                'trt_fp16_enable': str(mode != 'trt-fp32'), 'trt_int8_enable': 'False',
                'trt_engine_cache_enable': 'True', 'trt_engine_cache_path': str(engine_dir),
                'trt_timing_cache_enable': 'True', 'trt_timing_cache_path': str(timing_dir),
                'trt_max_workspace_size': str(args.workspace_mb * 2 ** 20),
                'trt_min_subgraph_size': '1', 'trt_builder_optimization_level': '3',
            }))
        else:
            report['setup_kind'] = 'session_initialization'
        save_json(path, report)
        started = time.perf_counter()
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        report['setup_seconds'] = time.perf_counter() - started
        session.disable_fallback()
        report['providers'] = session.get_providers()
        report['provider_options'] = session.get_provider_options()
        if required not in session.get_providers():
            raise RuntimeError(f'{required} did not activate')
        report['status'] = 'numerical_check'
        save_json(path, report)
        if sampler is not None:
            sampler.phase('first_forward')
        actual = session.run(['logits'], {'image': image})[0]
        profile = Path(session.end_profiling())
        if sampler is not None:
            sampler.phase('validation')
        nodes = [event for event in json.loads(profile.read_text())
                 if event.get('cat') == 'Node' and event.get('args', {}).get('provider')]
        placement = Counter(event['args']['provider'] for event in nodes)
        report['profile'] = str(profile)
        report['placement'] = dict(placement)
        if not placement.get(required):
            raise RuntimeError(f'No recorded execution on {required}')
        report['numerical_check'] = differences(actual, reference, args.rtol, args.atol)
        del actual, nodes
        if not report['numerical_check']['finite']:
            raise ValueError('Nonfinite logits; timing suppressed')
        if ((args.require_close or mode.endswith('-fp32'))
                and not report['numerical_check']['fp32_allclose']):
            raise ValueError('FP32 tolerance exceeded for baseline or --require-close')
        if sampler is not None:
            sampler.phase('warmup')
        for _ in range(args.warmup):
            session.run(['logits'], {'image': image})
        report['status'] = 'timing'
        save_json(path, report)
        if sampler is not None:
            sampler.pause()
        report['timing'] = benchmark_session(session, [image], 0, args.iterations)
        report['timing']['p95_ms'] = float(np.percentile(report['timing']['samples_ms'], 95))
        if sampler is not None:
            report['status'] = 'steady_state_memory'
            save_json(path, report)
            sampler.phase('steady_state')
            for _ in range(args.memory_iterations):
                session.run(['logits'], {'image': image})
            sampler.pause()
        report['status'] = 'completed'
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if sampler is not None:
            try:
                report['memory'] = sampler.stop()
                if (not cpu and report['status'] == 'completed'
                        and not report['memory']['overall_sampled_peak_gpu_process_bytes']):
                    raise RuntimeError('NVML observed no process VRAM despite GPU execution; '
                                       'check process-ID visibility and NVML support')
            except Exception as error:
                report['memory_error'] = str(error)
                if report['status'] == 'completed':
                    report.update(status='failed', error=f'Memory logging failed: {error}')
        save_json(path, report)
        print_result(report)
        del session
        gc.collect()
        if not cpu:
            torch.cuda.empty_cache()
    if report['status'] != 'completed':
        raise RuntimeError(report.get('error', 'Benchmark failed'))


def memory_peak(report: dict[str, Any], phase: str, key: str) -> str:
    """Format a sampled absolute memory peak in MiB.

    :param report: Case results.
    :param phase: Memory phase name.
    :param key: RSS or process-GPU peak key.
    """
    value = report.get('memory', {}).get('phases', {}).get(phase, {}).get(key)
    return f'{value / 2 ** 20:.1f}' if value is not None else 'n/a'


def print_result(report: dict[str, Any]) -> None:
    """Print timings and precision differences for one completed or failed case.

    :param report: Benchmark result.
    """
    label = f'K={report["k"]} {report["mode"]}'
    if report['status'] != 'completed':
        print(f'{label}: FAILED: {report.get("error", report["status"])}', flush=True)
        return
    timing, check = report['timing'], report['numerical_check']
    close = 'PASS' if check['fp32_allclose'] else 'NOT MET'
    print(f'{label}: median {timing["median_ms"]:.3f} ms, '
          f'{timing["images_per_second"]:.3f} images/s; FP32 tolerance {close}', flush=True)
    print(f'  max/mean logit error {check["max_abs_logit_error"]:.6g}/'
          f'{check["mean_abs_logit_error"]:.6g}; '
          f'mask disagreement {100 * check["binary_disagreement"]:.6f}%; '
          f'max probability error {check["max_abs_probability_error"]:.6g}', flush=True)
    print(f'  placement: {report["placement"]}', flush=True)
    if report.get('memory'):
        for phase in ('setup', 'first_forward', 'validation', 'warmup', 'steady_state'):
            rss = memory_peak(report, phase, 'peak_rss_bytes')
            gpu = memory_peak(report, phase, 'peak_gpu_process_bytes')
            print(f'  {phase} sampled peaks: RSS {rss} MiB; process VRAM {gpu} MiB',
                  flush=True)


def sweep(args: argparse.Namespace) -> None:
    """Run isolated cases, retain full logs, and print each result plus a final table.

    :param args: Parsed command options.
    """
    summaries = []
    failures = []
    for mode in args.mode:
        for tiles in args.k:
            label = f'k{tiles}_{mode}'
            if ((args.run_dir / label).exists()
                    or (args.run_dir / f'{label}.log').exists()):
                raise FileExistsError(f'Existing case {label}; choose a new --run-dir')
    for mode in args.mode:
        for tiles in args.k:
            label = f'k{tiles}_{mode}'
            print(f'Running {label}; engine build may take several minutes', flush=True)
            command = [sys.executable, '-u', '-m', 'onnx_perf.benchmark_precision',
                       '--stage', 'benchmark', '--k', str(tiles), '--mode', mode,
                       '--output-dir', str(args.output_dir), '--run-dir', str(args.run_dir),
                       '--warmup', str(args.warmup),
                       '--iterations', str(args.iterations),
                       '--workspace-mb', str(args.workspace_mb),
                       '--rtol', str(args.rtol), '--atol', str(args.atol),
                       '--memory-interval-ms', str(args.memory_interval_ms),
                       '--memory-iterations', str(args.memory_iterations)]
            if args.threads is not None:
                command.extend(['--threads', str(args.threads)])
            if not args.memory:
                command.append('--no-memory')
            if args.cold_cache:
                command.append('--cold-cache')
            if args.ort_root is not None:
                command.extend(['--ort-root', str(args.ort_root)])
            if args.require_close:
                command.append('--require-close')
            log_path = args.run_dir / f'{label}.log'
            with log_path.open('w') as log:
                result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=log,
                                        stderr=subprocess.STDOUT, check=False)
            report_path = args.run_dir / label / 'report.json'
            report = None
            if report_path.exists():
                report = json.loads(report_path.read_text())
                print_result(report)
                summaries.append(report)
            else:
                print(f'{label}: failed before report creation', flush=True)
            if (result.returncode or report is None
                    or report.get('status') != 'completed'):
                failures.append(label)
                print(f'  See {log_path}', flush=True)
                tail = '\n'.join(log_path.read_text(errors='replace').splitlines()[-12:])
                print(tail, flush=True)
    save_json(args.run_dir / 'summary.json', {'results': summaries, 'failures': failures})
    print('\nK    Mode          Median ms  Images/s  RSS setup/first/steady MiB  '
          'VRAM setup/first/steady MiB  FP32 tolerance', flush=True)
    for report in summaries:
        timing = report.get('timing', {})
        if not timing or report['status'] != 'completed':
            continue
        close = 'PASS' if report['numerical_check']['fp32_allclose'] else 'NOT MET'
        rss = '/'.join(memory_peak(report, phase, 'peak_rss_bytes')
                       for phase in ('setup', 'first_forward', 'steady_state'))
        gpu = '/'.join(memory_peak(report, phase, 'peak_gpu_process_bytes')
                       for phase in ('setup', 'first_forward', 'steady_state'))
        print(f'{report["k"]:<4} {report["mode"]:<13} {timing["median_ms"]:9.3f} '
              f'{timing["images_per_second"]:9.3f}  {rss:>26}  {gpu:>27}  {close}', flush=True)
    print(f'Full results: {args.run_dir}', flush=True)
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',
                        choices=('prepare', 'repair-fp16', 'benchmark', 'sweep'), required=True)
    parser.add_argument('--k', nargs='+', type=int, choices=(128, 192, 256),
                        default=[128, 192, 256])
    parser.add_argument('--mode', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--checkpoint', type=Path,
                        default=PROJECT_ROOT / 'checkpoints/baseline_dis/best.pt')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--ort-root', type=Path,
                        default=DEFAULT_RUNTIME if DEFAULT_RUNTIME.is_dir() else None)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--threads', type=int,
                        help='intra-op threads: default 8 for CPU, 4 for GPU')
    parser.add_argument('--memory', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--memory-interval-ms', type=float, default=50)
    parser.add_argument('--memory-iterations', type=int, default=5)
    parser.add_argument('--cold-cache', action='store_true',
                        help='use fresh per-case TensorRT caches to measure engine-build peaks')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=30)
    parser.add_argument('--workspace-mb', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42,
                        help='preparation seed; benchmarks use the saved input')
    parser.add_argument('--rtol', type=float, default=1e-3)
    parser.add_argument('--atol', type=float, default=1e-3)
    parser.add_argument('--require-close', action='store_true',
                        help='stop a case before timing if it exceeds FP32 tolerances')
    args = parser.parse_args()
    if ((args.threads is not None and args.threads < 1)
            or min(args.iterations, args.workspace_mb, args.memory_iterations) < 1
            or not all(math.isfinite(value) for value in
                       (args.memory_interval_ms, args.rtol, args.atol))
            or args.memory_interval_ms <= 0 or args.warmup < 0
            or args.rtol < 0 or args.atol < 0):
        parser.error('invalid thread, iteration, workspace, warmup, or tolerance value')
    if len(set(args.k)) != len(args.k) or len(set(args.mode)) != len(args.mode):
        parser.error('duplicate K values or modes')
    if args.stage == 'benchmark' and (len(args.k) != 1 or len(args.mode) != 1):
        parser.error('benchmark requires exactly one --k and --mode')
    args.output_dir = args.output_dir.resolve()
    args.checkpoint = args.checkpoint.resolve()
    if args.ort_root is not None:
        args.ort_root = args.ort_root.resolve()
        if not (args.ort_root / 'onnxruntime').is_dir():
            parser.error('--ort-root must contain the onnxruntime package')
        sys.path.insert(0, str(args.ort_root))
    if args.stage != 'sweep':
        import torch

        args.threads = args.threads or (8 if args.stage in ('prepare', 'repair-fp16')
                                      or args.mode[0] == 'cpu-fp32' else 4)
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
    if args.stage == 'prepare':
        prepare(args)
    elif args.stage == 'repair-fp16':
        repair_fp16(args)
    else:
        if args.run_dir is None:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            args.run_dir = args.output_dir / 'runs' / stamp
        args.run_dir = args.run_dir.resolve()
        args.run_dir.mkdir(parents=True, exist_ok=True)
        if args.stage == 'benchmark':
            benchmark(args)
        else:
            sweep(args)


if __name__ == '__main__':
    main()
