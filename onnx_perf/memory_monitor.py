"""Sample another process so native ORT/TensorRT calls cannot block memory logging."""

from __future__ import annotations

import json
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
from pathlib import Path
import time
from typing import Any


def _lifetime_peak_rss(pid: int) -> int | None:
    """Read Linux's process-lifetime resident high-water mark.

    :param pid: Process ID.
    """
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None


def _worker(pid: int, gpu: bool, interval: float, directory: str,
            connection: Connection) -> None:
    """Collect phased process RSS and NVML samples in an independent process.

    :param pid: Benchmark process ID.
    :param gpu: Whether NVML logging is required.
    :param interval: Sampling period in seconds.
    :param directory: Trace/report directory.
    :param connection: Parent command channel.
    """
    root = Path(directory)
    summary: dict[str, Any] = {
        'pid': pid, 'sampler_pid': os.getpid(), 'interval_ms': interval * 1000,
        'method': 'independent process; process RSS and NVML compute-process VRAM',
        'sampling_paused_during_timing': True, 'phases': {}, 'errors': [],
        'trace': str(root / 'memory.jsonl'),
        'peak_caveat': 'Sampled peaks are lower bounds; sub-interval spikes may be missed',
    }
    nvml = None
    initialized = False
    trace = None
    try:
        import psutil

        process = psutil.Process(pid)
        summary['psutil_version'] = psutil.__version__
        devices = []
        if gpu:
            import pynvml as nvml

            nvml.nvmlInit()
            initialized = True
            from importlib.metadata import version

            summary['nvidia_ml_py_version'] = version('nvidia-ml-py')
            summary['driver_version'] = str(nvml.nvmlSystemGetDriverVersion())
            for index in range(nvml.nvmlDeviceGetCount()):
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                uuid = nvml.nvmlDeviceGetUUID(handle)
                name = nvml.nvmlDeviceGetName(handle)
                nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                devices.append((handle, str(uuid), str(name)))
            if not devices:
                raise RuntimeError('NVML reports no NVIDIA GPUs')
        summary['devices'] = [{'uuid': uuid, 'name': name} for _, uuid, name in devices]
        trace = (root / 'memory.jsonl').open('w', buffering=1)
        started = time.monotonic()
        phase: str | None = 'baseline'

        def sample() -> None:
            if phase is None:
                return
            rss = process.memory_info().rss
            snapshot: dict[str, Any] = {
                'elapsed_seconds': time.monotonic() - started, 'phase': phase,
                'rss_bytes': rss, 'lifetime_peak_rss_bytes': _lifetime_peak_rss(pid),
                'gpu': {},
            }
            for handle, uuid, _ in devices:
                processes = nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                allocations = [item.usedGpuMemory for item in processes if item.pid == pid]
                if any(value is None or value == nvml.NVML_VALUE_NOT_AVAILABLE_ulonglong.value
                       for value in allocations):
                    raise RuntimeError(f'NVML process memory unavailable for {uuid}')
                used = max(allocations, default=0)
                device_used = int(nvml.nvmlDeviceGetMemoryInfo(handle).used)
                snapshot['gpu'][uuid] = {'process_bytes': used, 'device_used_bytes': device_used}
            process_gpu = sum(value['process_bytes'] for value in snapshot['gpu'].values())
            snapshot['gpu_process_bytes'] = process_gpu if gpu else None
            state = summary['phases'].setdefault(phase, {
                'baseline': snapshot, 'samples': 0, 'peak_rss_bytes': rss,
                'peak_gpu_process_bytes': process_gpu if gpu else None,
                'peak_gpu_devices': {},
            })
            state['samples'] += 1
            state['end'] = snapshot
            state['peak_rss_bytes'] = max(state['peak_rss_bytes'], rss)
            if gpu:
                state['peak_gpu_process_bytes'] = max(state['peak_gpu_process_bytes'], process_gpu)
            state['peak_rss_above_baseline_bytes'] = (
                state['peak_rss_bytes'] - state['baseline']['rss_bytes'])
            state['peak_gpu_above_baseline_bytes'] = (
                state['peak_gpu_process_bytes'] - state['baseline']['gpu_process_bytes']
                if gpu else None)
            for uuid, values in snapshot['gpu'].items():
                peaks = state['peak_gpu_devices'].setdefault(uuid, values.copy())
                for key, value in values.items():
                    peaks[key] = max(peaks[key], value)
            trace.write(json.dumps(snapshot, allow_nan=False) + '\n')

        sample()
        connection.send(('ready', None))
        while process.is_running():
            if connection.poll(interval if phase is not None else 0.25):
                command, value = connection.recv()
                sample()
                if command == 'stop':
                    connection.send(('stopped', None))
                    break
                if command == 'phase':
                    phase = value
                    sample()
                elif command == 'pause':
                    phase = None
                else:
                    raise ValueError(f'Unknown sampler command: {command}')
                connection.send(('ok', None))
            elif phase is not None:
                sample()
    except (EOFError, BrokenPipeError):
        summary['parent_disconnected'] = True
    except Exception as error:
        message = f'{type(error).__name__}: {error}'
        summary['errors'].append(message)
        try:
            connection.send(('error', message))
        except (BrokenPipeError, OSError):
            pass
    finally:
        phases = list(summary['phases'].values())
        summary['overall_sampled_peak_rss_bytes'] = max(
            (item['peak_rss_bytes'] for item in phases), default=None)
        summary['overall_sampled_peak_gpu_process_bytes'] = max(
            (item['peak_gpu_process_bytes'] for item in phases
             if item['peak_gpu_process_bytes'] is not None), default=None)
        summary['lifetime_peak_rss_bytes_at_stop'] = _lifetime_peak_rss(pid)
        if trace is not None:
            trace.close()
        (root / 'memory.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        if initialized:
            nvml.nvmlShutdown()
        connection.close()


class ProcessMemorySampler:
    """Manage phased RSS/VRAM logging without sampling on the timed inference thread."""

    def __init__(self, directory: Path, gpu: bool, interval_ms: float = 50) -> None:
        """Configure a sampler for this benchmark process.

        :param directory: Destination for raw samples and memory summary.
        :param gpu: Require NVML process-memory support.
        :param interval_ms: Sampling period in milliseconds.
        """
        self.directory = directory
        self.gpu = gpu
        self.interval_ms = interval_ms
        self.connection: Connection | None = None
        self.process: Any = None

    def _receive(self, expected: str) -> None:
        if self.connection is None or not self.connection.poll(30):
            raise RuntimeError('Memory sampler did not respond within 30 seconds')
        status, message = self.connection.recv()
        if status != expected:
            raise RuntimeError(f'Memory sampler {status}: {message}')

    def start(self) -> None:
        """Start the independent observer and require successful metric initialization."""
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=_worker,
            args=(os.getpid(), self.gpu, self.interval_ms / 1000, str(self.directory), child),
            daemon=True,
        )
        self.process.start()
        child.close()
        self._receive('ready')

    def phase(self, name: str) -> None:
        """Begin a separately summarized measurement phase.

        :param name: Unique phase name.
        """
        if self.connection is None:
            raise RuntimeError('Memory sampler is not started')
        self.connection.send(('phase', name))
        self._receive('ok')

    def pause(self) -> None:
        """Pause NVML/RSS sampling for uncontaminated latency measurements."""
        if self.connection is None:
            raise RuntimeError('Memory sampler is not started')
        self.connection.send(('pause', None))
        self._receive('ok')

    def stop(self) -> dict[str, Any]:
        """Stop the observer and return its persisted summary."""
        try:
            if self.process is not None and self.process.is_alive():
                if self.connection is None:
                    raise RuntimeError('Memory sampler has no command connection')
                self.connection.send(('stop', None))
                self._receive('stopped')
                self.process.join(timeout=10)
        finally:
            if self.process is not None and self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=10)
            if self.connection is not None:
                self.connection.close()
                self.connection = None
        path = self.directory / 'memory.json'
        if not path.exists():
            raise RuntimeError('Memory sampler exited without writing a report')
        result = json.loads(path.read_text())
        if result['errors']:
            raise RuntimeError('; '.join(result['errors']))
        return result
