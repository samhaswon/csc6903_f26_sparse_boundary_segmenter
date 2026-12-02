import contextlib
import io
import unittest

import torch

from benchmark import (
    BenchmarkResult,
    CPUMemoryUsage,
    GPUMemoryUsage,
    peak_memory_usage,
    print_result,
)


class BenchmarkMemoryTest(unittest.TestCase):
    def test_cpu_reports_process_ram_without_cuda_labels(self) -> None:
        memory = peak_memory_usage(torch.device("cpu"))
        self.assertIsInstance(memory, CPUMemoryUsage)
        self.assertGreater(memory.resident_bytes, 0)
        self.assertGreaterEqual(memory.lifetime_peak_resident_bytes, memory.resident_bytes)
        result = BenchmarkResult("CPU fp32 eager", 1.0, (0.1,), memory, memory)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_result(result)
        report = output.getvalue()
        self.assertIn("warm-up process RSS:", report)
        self.assertIn("inference process RSS:", report)
        self.assertIn("process lifetime peak RSS:", report)
        self.assertNotIn("GPU memory", report)
        self.assertNotIn("peak reserved", report)

    def test_cuda_allocator_report_retains_existing_fields(self) -> None:
        memory = GPUMemoryUsage(2**20, 2 * 2**20)
        result = BenchmarkResult("CUDA fp32 eager", 1.0, (0.1,), memory, memory)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_result(result)
        report = output.getvalue()
        self.assertIn("warm-up peak allocated: 1.0 MiB", report)
        self.assertIn("inference peak reserved:  2.0 MiB", report)
        self.assertIn("Memory is process-local PyTorch allocator usage", report)
        self.assertNotIn("RSS", report)


if __name__ == "__main__":
    unittest.main()
