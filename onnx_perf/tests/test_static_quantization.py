"""Regression coverage for attention guards during INT8 preprocessing."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader
from onnxruntime.quantization.calibrate import load_tensors_data

from onnx_perf.quantize_static import calibrate_model, preprocess_model


class TwoImageReader(CalibrationDataReader):
    """Provide inputs whose extremes occur in separate calibration samples."""

    def __init__(self) -> None:
        self.inputs = iter([{"image": np.full((1, 1, 2, 2), value, dtype=np.float32)}
                            for value in (-3, 7)])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self.inputs, None)


class StaticPreprocessingTest(unittest.TestCase):
    """Protect the tiny denominator guard required by zero-valued attention heads."""

    def test_attention_epsilon_survives_preprocessing(self) -> None:
        """Zero numerator and denominator must produce zero rather than NaN."""
        epsilon = numpy_helper.from_array(np.array(1e-15, dtype=np.float32), "epsilon")
        graph = helper.make_graph(
            [helper.make_node("Add", ["denominator", "epsilon"], ["guarded"]),
             helper.make_node("Div", ["numerator", "guarded"], ["output"])],
            "attention_denominator_guard",
            [helper.make_tensor_value_info("numerator", TensorProto.FLOAT, [1]),
             helper.make_tensor_value_info("denominator", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
            initializer=[epsilon],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.onnx"
            destination = Path(directory) / "prepared.onnx"
            onnx.save(model, source)
            preprocess_model(source, destination, threads=1)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(str(destination), sess_options=options,
                                           providers=["CPUExecutionProvider"])
            output = session.run(None, {
                "numerator": np.array([0], dtype=np.float32),
                "denominator": np.array([0], dtype=np.float32),
            })[0]
            np.testing.assert_array_equal(output, np.array([0], dtype=np.float32))
            output = session.run(None, {
                "numerator": np.array([1e-15], dtype=np.float32),
                "denominator": np.array([0], dtype=np.float32),
            })[0]
            np.testing.assert_allclose(output, np.array([1], dtype=np.float32))

    def test_calibration_retains_extremes_from_every_image(self) -> None:
        """Prevent a buffer cap from silently discarding previous image ranges."""
        weight = numpy_helper.from_array(np.full((1, 1, 1, 1), 2, dtype=np.float32), "weight")
        graph = helper.make_graph(
            [helper.make_node("Conv", ["image", "weight"], ["output"])],
            "calibration_extremes",
            [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 2, 2])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 2, 2])],
            initializer=[weight],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.onnx"
            cache_path = Path(directory) / "calibration.json"
            onnx.save(model, source)
            calibrate_model(source, cache_path, TwoImageReader(), ["CPUExecutionProvider"], 1)
            ranges = load_tensors_data(cache_path)
            np.testing.assert_array_equal(ranges["image"].range_value[0], [-3])
            np.testing.assert_array_equal(ranges["image"].range_value[1], [7])
            np.testing.assert_array_equal(ranges["output"].range_value[0], [-6])
            np.testing.assert_array_equal(ranges["output"].range_value[1], [14])


if __name__ == "__main__":
    unittest.main()
