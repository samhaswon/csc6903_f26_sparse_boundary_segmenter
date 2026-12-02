"""Check runtime variants on three real DIS-TE1 images without changing model weights."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from benchmark import prepare_image
from export_onnx import SegmentationLogits, load_model

from .paths import DEFAULT_CHECKPOINT, RESULTS_DIR
from .runtime_onnx import preload_libraries
from .runtime_optimization import specialize


def errors(actual: np.ndarray, expected: np.ndarray) -> dict[str, float | bool]:
    """Measure logit and foreground-mask agreement.

    :param actual: Optimized logits.
    :param expected: Original eager float32 logits.
    :return: Numerical differences and finite-output status.
    """
    difference = actual.astype(np.float32) - expected
    probability = torch.from_numpy(actual.astype(np.float32)).sigmoid().numpy()
    reference_probability = torch.from_numpy(expected).sigmoid().numpy()
    return {"max_abs_logit_error": float(np.abs(difference).max()),
            "mean_abs_logit_error": float(np.abs(difference).mean()),
            "max_abs_probability_error": float(np.abs(probability - reference_probability).max()),
            "binary_disagreement": float(np.mean((actual > 0) != (expected > 0))),
            "finite": bool(np.isfinite(actual).all())}


def main() -> None:
    torch.set_num_threads(4)
    paths = sorted(Path("/home/samuel/ai_data/DIS5K/DIS-TE1/im").glob("*.jpg"))
    paths = [paths[0], paths[len(paths) // 2], paths[-1]]
    images = [prepare_image(path, 1024, torch.device("cpu")) for path in paths]
    report: dict[str, object] = {"images": [str(path) for path in paths]}
    references: list[np.ndarray] = []
    model = load_model(DEFAULT_CHECKPOINT).cuda().eval()
    with torch.inference_mode():
        for image in images:
            references.append(model(image.cuda())["logits"].cpu().numpy())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    for variant in ("cached", "sdpa_compile_channels", "sdpa_fp16"):
        model = load_model(DEFAULT_CHECKPOINT).cuda().eval()
        with torch.inference_mode():
            specialize(model, variant, 1024)
            dtype = torch.float16 if "fp16" in variant else torch.float32
            model.to(dtype=dtype)
            layout = torch.channels_last if "channels" in variant else torch.contiguous_format
            model.to(memory_format=layout)
            module = SegmentationLogits(model).eval()
            if "compile" in variant:
                module = torch.compile(module, fullgraph=True)
            results: list[dict[str, float | bool]] = []
            for image, reference in zip(images, references):
                device_image = image.cuda().to(dtype=dtype, memory_format=layout)
                result = module(device_image).float().cpu().numpy()
                results.append(errors(result, reference))
            report["pytorch_" + variant] = results
        del model, module, device_image
        gc.collect()
        torch.cuda.empty_cache()
    directory = RESULTS_DIR
    os.chdir(directory)
    preload_libraries()
    for variant in ("original", "cached", "folded_lowered"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(directory / f"full_{variant}.onnx"), options,
                                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError("CUDA execution provider did not activate")
        report["onnx_cuda_" + variant] = [
            errors(session.run(None, {"image": image.numpy()})[0], reference)
            for image, reference in zip(images, references)]
        del session
        gc.collect()
    for variant, fp16 in (("original", False), ("folded_lowered", False),
                          ("cached", True), ("folded_lowered", True)):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        cache = directory / f"ort_full_{variant}_trt_all_False_{fp16}_1/engines"
        provider_options = {"trt_engine_cache_enable": "True", "trt_engine_cache_path": str(cache),
                            "trt_fp16_enable": str(fp16),
                            "trt_max_workspace_size": str(512 * 2 ** 20)}
        session = ort.InferenceSession(
            str(directory / f"full_{variant}.onnx"), options,
            providers=[("TensorrtExecutionProvider", provider_options),
                       "CUDAExecutionProvider", "CPUExecutionProvider"])
        if "TensorrtExecutionProvider" not in session.get_providers():
            raise RuntimeError("TensorRT execution provider did not activate")
        report[f"onnx_trt_{variant}_fp16_{fp16}"] = [
            errors(session.run(None, {"image": image.numpy()})[0], reference)
            for image, reference in zip(images, references)]
        del session
        gc.collect()
    (directory / "real_image_validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
