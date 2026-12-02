"""Evaluate the DIS submodule's IS-Net checkpoint with independent settings."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from evaluate import MetricProcessPool, configure_cuda, paired_files, skin_evaluation_pairs


DIS_REPO_DIR: Path = Path(__file__).resolve().parent / "DIS"
# CHECKPOINT_PATH: Path = DIS_REPO_DIR / "saved_models" / "IS-Net-DIS" / "isnet.pth"
CHECKPOINT_PATH: Path = DIS_REPO_DIR / "saved_models" / "IS-Net-Skin-2" / "isnet.pth"
IMAGE_SIZE: int = 1024
IOU_AT: float = 0.5
COMPILE_MODEL: bool = True
USE_AMP: bool = False
DO_HCE: bool = True
SKIN_DS: bool = True
DIS_VALIDATION: bool = False  # Overrides SKIN_DS, DIS_QUICK, and DIS_FOLD when True.
DIS_QUICK: bool = False
DIS_FOLD: int = 1
DIS_DATA_DIR: str = "/home/samuel/ai_data/DIS5K"
SKIN_IMAGE_DIR: str = "/home/samuel/da/skindataset/images"
SKIN_MASK_DIR: str = "/home/samuel/da/skindataset/masks"
SKIN_VALIDATION: bool = True  # Select validation instead of test when SKIN_DS is True.
BINARIZE_PREDICTION: bool = False


@lru_cache(maxsize=1)
def isnet_model_class() -> type[nn.Module]:
    """Import IS-Net directly without altering sys.path or importing its training code.

    :return: ISNetDIS class from the initialized DIS submodule.
    """
    source = Path(DIS_REPO_DIR) / "IS-Net" / "models" / "isnet.py"
    if not source.is_file():
        raise FileNotFoundError(f"IS-Net source missing at {source}; initialize the DIS submodule")
    module_name = "_sparse_boundary_dis_isnet"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load IS-Net source at {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module.ISNetDIS


def load_checkpoint_model(checkpoint_path: Path) -> nn.Module:
    """Load IS-Net weights from the submodule's existing checkpoint.

    :param checkpoint_path: Raw IS-Net state dictionary or state_dict/model wrapper.
    :return: Uncompiled ISNetDIS model in evaluation mode on CPU.
    """
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping):
        for key in ("state_dict", "model"):
            if key in state:
                state = state[key]
                break
    if not isinstance(state, Mapping) or not state or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError(
            f"checkpoint {checkpoint_path} does not contain an IS-Net state dictionary"
        )
    model = isnet_model_class()()
    model.load_state_dict({
        key.removeprefix("_orig_mod.").removeprefix("module."): value
        for key, value in state.items()
    }, strict=True)
    return model.eval()


def inference(
    model: nn.Module,
    image: Image.Image | np.ndarray,
    device: torch.device | str,
) -> np.ndarray:
    """Follow IS-Net's resize, normalization, and primary probability-map inference.

    :param model: ISNetDIS model on the requested device.
    :param image: PIL image or uint8 RGB NumPy array in height/width/channel order.
    :param device: Device holding model weights.
    :return: Original-resolution uint8 mask, continuous unless binarization is enabled.
    """
    if IMAGE_SIZE < 1:
        raise ValueError("IMAGE_SIZE must be positive")
    rgb = np.array(image.convert("RGB")) if isinstance(image, Image.Image) else np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected a uint8 RGB image with shape [height, width, 3]")
    device = torch.device(device)
    with torch.inference_mode(), torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=USE_AMP
    ):
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
        tensor = F.interpolate(
            tensor.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        ).to(torch.uint8)
        tensor = tensor.float().div(255.0).sub(0.5).to(device)
        probabilities = model(tensor)[0][0]
        if probabilities.ndim != 4 or probabilities.shape[:2] != (1, 1):
            raise ValueError("IS-Net's primary prediction must have shape [1, 1, height, width]")
        prediction = F.interpolate(
            probabilities.float(), size=rgb.shape[:2], mode="bilinear", align_corners=False
        )[0, 0]
        minimum, maximum = prediction.amin(), prediction.amax()
        span = maximum - minimum
        epsilon = 4 * torch.finfo(prediction.dtype).eps
        prediction = torch.where(
            span > epsilon, (prediction - minimum) / span.clamp_min(epsilon), 0.0
        )
        if BINARIZE_PREDICTION:
            prediction = (prediction > 0.5).float()
        return prediction.mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()


def evaluation_pairs() -> list[tuple[Path, Path]]:
    """Select DIS validation, the skin slice, or DIS test folds using this script's settings.

    :return: Nonempty image/mask pairs, sorted within each selected dataset.
    """
    if DIS_VALIDATION:
        directory = Path(DIS_DATA_DIR) / "DIS-VD"
        pairs = paired_files(directory / "im", directory / "gt")
    elif SKIN_DS:
        pairs = skin_evaluation_pairs(
            SKIN_IMAGE_DIR, SKIN_MASK_DIR, validation=SKIN_VALIDATION
        )
    else:
        folds = [DIS_FOLD] if DIS_QUICK else list(range(1, 5))
        if any(fold not in range(1, 5) for fold in folds):
            raise ValueError("DIS_FOLD must be in [1, 4]")
        pairs = []
        for fold in folds:
            directory = Path(DIS_DATA_DIR) / f"DIS-TE{fold}"
            pairs.extend(paired_files(directory / "im", directory / "gt"))
    if not pairs:
        raise RuntimeError("the selected evaluation dataset is empty")
    return pairs


def main() -> None:
    """Evaluate IS-Net with the same metrics and process-pool flow as evaluate.py."""
    start = time.perf_counter()
    if not 0 <= IOU_AT <= 1:
        raise ValueError("IOU_AT must be in [0, 1]")
    pairs = evaluation_pairs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_cuda()
        if USE_AMP and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 support is required when USE_AMP=True")
    model = load_checkpoint_model(Path(CHECKPOINT_PATH)).to(device)
    if COMPILE_MODEL:
        model = torch.compile(model)
    print(f"IS-Net checkpoint: {CHECKPOINT_PATH}; device={device}; input={IMAGE_SIZE}x{IMAGE_SIZE}")
    metric_pool = MetricProcessPool(include_hce=DO_HCE, iou_threshold=IOU_AT)
    inference_time = 0.0
    try:
        for image_path, mask_path in tqdm(pairs, desc="IS-Net inference", total=len(pairs)):
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"could not read mask: {mask_path}")
            with Image.open(image_path) as image:
                inference_start = time.perf_counter()
                prediction = inference(model, image, device)
                inference_time += time.perf_counter() - inference_start
            metric_pool.submit(prediction, mask)
        results = metric_pool.finish()
    except BaseException:
        metric_pool.terminate()
        raise
    elapsed = time.perf_counter() - start
    f_result = results["f_measure"]
    e_result = results["e_measure"]
    hce_result = float(results["hce"]) if DO_HCE else float("nan")
    print(f"mIoU:     {float(results['iou']):.8f}\n"
          f"mIoU@{IOU_AT:g}: {float(results['iou_at']):.8f}\n"
          f"S-measure: {float(results['s_measure']):.8f}\n"
          f"F-measure (adaptive/mean/max): {f_result['adp']:.8f} / "
          f"{np.mean(f_result['curve']):.8f} / {np.max(f_result['curve']):.8f}\n"
          f"Weighted F-measure: {float(results['weighted_f_measure']):.8f}\n"
          f"E-measure (adaptive/mean/max): {e_result['adp']:.8f} / "
          f"{np.mean(e_result['curve']):.8f} / {np.max(e_result['curve']):.8f}\n"
          f"MAE:      {float(results['mae']):.8f}\n"
          f"HCE:      {hce_result:.1f}\n")
    print(f"Time: {elapsed:.2f}s")
    print(f"Inference time: {inference_time:.4f}s")


if __name__ == "__main__":
    main()
