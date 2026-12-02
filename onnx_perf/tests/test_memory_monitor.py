"""Verify process memory observation and provenance reuse without model inference."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from onnx_perf.benchmark_precision import preparation_matches
from onnx_perf.memory_monitor import ProcessMemorySampler


class MemoryMonitorTests(unittest.TestCase):
    def test_phases_capture_resident_allocation_and_pause(self) -> None:
        """Capture RSS growth, keep phases separate, and stop polling during timings."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            sampler = ProcessMemorySampler(directory, gpu=False, interval_ms=10)
            sampler.start()
            try:
                sampler.phase('setup')
                allocation = bytearray(8 * 2 ** 20)
                for offset in range(0, len(allocation), 4096):
                    allocation[offset] = 1
                sampler.pause()
                trace_path = directory / 'memory.jsonl'
                paused_lines = len(trace_path.read_text().splitlines())
                time.sleep(0.05)
                self.assertEqual(len(trace_path.read_text().splitlines()), paused_lines)
                sampler.phase('steady_state')
                sampler.pause()
                del allocation
            finally:
                result = sampler.stop()
            setup = result['phases']['setup']
            self.assertGreater(setup['peak_rss_above_baseline_bytes'], 4 * 2 ** 20)
            self.assertIn('steady_state', result['phases'])
            self.assertIsNone(setup['peak_gpu_process_bytes'])
            samples = [json.loads(line) for line in trace_path.read_text().splitlines()]
            self.assertEqual({item['phase'] for item in samples},
                             {'baseline', 'setup', 'steady_state'})

    def test_sampler_runs_while_parent_holds_gil(self) -> None:
        """Keep observing during a parent GIL hold, as native engine setup may do."""
        with tempfile.TemporaryDirectory() as temporary:
            sampler = ProcessMemorySampler(Path(temporary), gpu=False, interval_ms=10)
            sampler.start()
            old_interval = sys.getswitchinterval()
            try:
                sampler.phase('setup')
                sys.setswitchinterval(1)
                deadline = time.monotonic() + 0.15
                while time.monotonic() < deadline:
                    pass
                sampler.pause()
            finally:
                sys.setswitchinterval(old_interval)
                result = sampler.stop()
            self.assertGreaterEqual(result['phases']['setup']['samples'], 3)


class PreparationReuseTests(unittest.TestCase):
    def test_legacy_fingerprint_keeps_verified_exports_reusable(self) -> None:
        """A logging-only update must not invalidate exports from the stopped sweep."""
        existing = {'checkpoint_sha256': 'weights', 'swin_code_sha256': 'swin',
                    'preparation_code_sha256': 'old module'}
        expected = {**existing, 'preparation_code_sha256': 'prepare function',
                    'preparation_fingerprint_version': 2}
        self.assertTrue(preparation_matches(existing, expected))
        self.assertFalse(preparation_matches(existing,
                                            {**expected, 'checkpoint_sha256': 'other weights'}))
        self.assertFalse(preparation_matches(expected,
                                            {**expected, 'preparation_code_sha256': 'changed'}))


if __name__ == '__main__':
    unittest.main()
