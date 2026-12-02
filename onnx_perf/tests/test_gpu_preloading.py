"""Check GPU library loading without requiring a GPU or TensorRT installation."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from onnx_perf import runtime_onnx


class GpuPreloadingTest(unittest.TestCase):
    def test_cuda_only_uses_nvidia_wheels_without_tensorrt(self) -> None:
        with patch.object(runtime_onnx.ort, "preload_dlls") as preload, \
                patch.object(runtime_onnx.ctypes, "CDLL") as load, \
                patch.dict(sys.modules, {"tensorrt_libs": None}):
            runtime_onnx.preload_libraries(tensor_rt=False)
        preload.assert_called_once_with(directory="")
        load.assert_not_called()

    def test_tensorrt_libraries_load_after_cuda(self) -> None:
        events: list[str] = []
        package = SimpleNamespace(__file__="/tmp/tensorrt_libs/__init__.py")
        with patch.object(runtime_onnx.ort, "preload_dlls",
                          side_effect=lambda **kwargs: events.append("cuda")) as preload, \
                patch.object(runtime_onnx.ctypes, "CDLL",
                             side_effect=lambda path, **kwargs: events.append(Path(path).name)), \
                patch.dict(sys.modules, {"tensorrt_libs": package}):
            runtime_onnx.preload_libraries()
        preload.assert_called_once_with(directory="")
        self.assertEqual(events, ["cuda", "libnvinfer.so.10", "libnvinfer_plugin.so.10",
                                  "libnvonnxparser.so.10"])


if __name__ == "__main__":
    unittest.main()
