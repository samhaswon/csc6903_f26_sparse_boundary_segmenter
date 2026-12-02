from __future__ import annotations

from collections.abc import Mapping
import multiprocessing as mp
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
from PIL.Image import Image as PILImage  # For typing
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from turbo_hce import relax_HCE, skeletonize
from metrics import EMeasure, FMeasure, MAEMeasure, SMeasure, WeightedFMeasure
from model import ModelConfig, SparseBoundarySegmenter
from data import IMAGENET_MEAN, IMAGENET_STD


IMAGE_SIZE: int = 1024
CHECKPOINT_DIR = "./checkpoints/"
IOU_AT: float = 0.5
COMPILE_MODEL = True
USE_AMP = False
DO_HCE = True
SKIN_DS = False
SKIN_VALIDATION: bool = False  # Select validation instead of test when SKIN_DS is True.
DIS_VALIDATION: bool = False  # Overrides SKIN_DS, DIS_QUICK, and DIS_FOLD when True.
DIS_QUICK = False
DIS_FOLD = 1  # In the range 1-4; only matters when DIS_QUICK is True
ROUTING_DIAGNOSTIC_NAMES = (
    "semantic_selected_tiles",
    "final_selected_tiles",
)


def configure_cuda() -> None:
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def load_checkpoint_model(checkpoint_path: Path) -> SparseBoundarySegmenter:
    """Load a training checkpoint into an uncompiled evaluation model."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"checkpoint {checkpoint_path} is not a mapping")

    config = checkpoint.get("config")
    if not isinstance(config, ModelConfig):
        raise ValueError("checkpoint does not contain a ModelConfig")
    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, Mapping):
        raise ValueError("checkpoint does not contain a model state dictionary")
    epoch = checkpoint.get("epoch")
    if isinstance(epoch, int):
        print(f"Checkpoint epoch: {epoch}")

    # Checkpoints created from ``torch.compile(model)`` carry this prefix.
    weights = {
        key.removeprefix("_orig_mod."): value
        for key, value in state_dict.items()
        if (
            isinstance(key, str)
            and isinstance(value, torch.Tensor)
            and not key.removeprefix("_orig_mod.").startswith("detail_proposal.")
        )
    }
    model = SparseBoundarySegmenter(config, load_pretrained_encoder=False)
    model.load_state_dict(weights, strict=True)
    return model


def iou(
        prediction: np.typing.NDArray[np.uint8],
        ground_truth: np.typing.NDArray[np.uint8]
) -> float:
    """
    Calculates the (mean) Intersection over Union (IoU) of the prediction.
    :param prediction: The method prediction mask.
    :param ground_truth: The ground truth mask.
    :return: The (m)IoU value.
    """
    assert prediction.shape == ground_truth.shape
    intersection = np.bitwise_and(prediction, ground_truth).sum()
    union = np.bitwise_or(prediction, ground_truth).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return intersection / union


def iou_at(
    prediction,
    labels,
    at: float = 0.5,
) -> float:
    """
    Calculates the (mean) Intersection over Union (IoU) of the prediction at a threshold value.

    :param prediction: The method prediction mask.
    :param labels: The ground truth mask.
    :param at: The threshold value (so mIoU@0.5, for example).
    :return: The (m)IoU value.
    """
    prediction = prediction.astype(np.float32) / 255.0
    labels = labels.astype(np.float32) / 255.0

    bin_pred = (prediction >= at).astype(np.float32)
    bin_lab = np.round(labels).astype(np.float32)

    inter = np.sum(bin_pred * bin_lab, axis=(0, 1))
    union = (
        np.sum(bin_pred, axis=(0, 1))
        + np.sum(bin_lab, axis=(0, 1))
        - inter
    )

    iou_v = np.mean((inter + 1e-6) / (union + 1e-6))
    return float(iou_v)


def calculate_hce(
        prediction: np.typing.NDArray[np.uint8],
        ground_truth: np.typing.NDArray[np.uint8]
) -> float:
    """Calculate the total Human Correction Effort for one image pair.

    :param prediction: Predicted uint8 mask.
    :param ground_truth: Ground-truth uint8 mask.
    :return: Sum of false-positive points and regions and false-negative points and regions.
    """
    skeleton = skeletonize(ground_truth > 128)
    hce_components = relax_HCE(
        ground_truth,
        prediction,
        skeleton,
        relax=5,
        epsilon=2.0,
    )
    return float(sum(hce_components))


def metric_worker(
    metric_name: str,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    iou_threshold: float = 0.5,
) -> None:
    """Consume image pairs and calculate one metric in an isolated process.

    :param metric_name: Metric assigned to this process.
    :param task_queue: Queue containing prediction and ground-truth arrays.
    :param result_queue: Queue receiving the final aggregate or an error.
    :param iou_threshold: Threshold used by the IoU-at-threshold metric.
    """
    try:
        measure = None
        if metric_name == "s_measure":
            measure = SMeasure()
        elif metric_name == "f_measure":
            measure = FMeasure()
        elif metric_name == "weighted_f_measure":
            measure = WeightedFMeasure()
        elif metric_name == "e_measure":
            measure = EMeasure()
        elif metric_name == "mae":
            measure = MAEMeasure()
        total = 0.0
        count = 0

        while True:
            item = task_queue.get()
            if item is None:
                break
            prediction, mask = item
            if metric_name == "iou":
                total += iou(prediction, mask)
            elif metric_name == "iou_at":
                total += iou_at(prediction, mask, at=iou_threshold)
            elif metric_name == "hce":
                total += calculate_hce(prediction, mask)
            elif measure is not None:
                measure.step(pred=prediction, gt=mask)
            else:
                raise ValueError(f"unknown metric worker: {metric_name}")
            count += 1

        if count == 0:
            raise RuntimeError(f"metric worker {metric_name} received no image pairs")
        if metric_name in {"iou", "iou_at", "hce"}:
            result: object = total / count
        elif metric_name == "s_measure":
            result = measure.get_results()["sm"]
        elif metric_name == "f_measure":
            result = measure.get_results()["fm"]
        elif metric_name == "weighted_f_measure":
            result = measure.get_results()["wfm"]
        elif metric_name == "e_measure":
            result = measure.get_results()["em"]
        else:
            result = measure.get_results()["mae"]
        result_queue.put((metric_name, result, None))
    except Exception as error:
        result_queue.put((metric_name, None, repr(error)))


class MetricProcessPool:
    """Maintain exactly one persistent worker process for each metric."""

    def __init__(self, include_hce: bool, iou_threshold: float = 0.5) -> None:
        metric_names = [
            "iou",
            "iou_at",
            "s_measure",
            "f_measure",
            "weighted_f_measure",
            "e_measure",
            "mae",
        ]
        if include_hce:
            metric_names.append("hce")
        context = mp.get_context("spawn")
        self.result_queue = context.Queue()
        self.task_queues = {name: context.Queue(maxsize=2) for name in metric_names}
        self.processes = {
            name: context.Process(
                target=metric_worker,
                args=(name, self.task_queues[name], self.result_queue, iou_threshold),
                name=f"metric-{name}",
            )
            for name in metric_names
        }
        for process in self.processes.values():
            process.start()

    def submit(self, prediction: np.ndarray, mask: np.ndarray) -> None:
        """Send an image pair to every metric process.

        :param prediction: Predicted uint8 mask.
        :param mask: Ground-truth uint8 mask.
        """
        for task_queue in self.task_queues.values():
            task_queue.put((prediction, mask))

    def finish(self) -> dict[str, object]:
        """Stop workers and return all final metric aggregates."""
        for task_queue in self.task_queues.values():
            task_queue.put(None)
        results: dict[str, object] = {}
        errors: list[str] = []
        for _ in self.processes:
            metric_name, result, error = self.result_queue.get()
            if error is None:
                results[metric_name] = result
            else:
                errors.append(f"{metric_name}: {error}")
        for process in self.processes.values():
            process.join()
        if errors:
            raise RuntimeError("metric worker failures: " + "; ".join(errors))
        return results

    def terminate(self) -> None:
        """Terminate all metric processes after an inference-side failure."""
        for process in self.processes.values():
            if process.is_alive():
                process.terminate()
        for process in self.processes.values():
            process.join()


def inference(
        model: nn.Module,
        image: np.ndarray | PILImage,
        device: torch.device | str,
        post_process: bool = False,
        routing_diagnostic_sums: dict[str, float] | None = None,
) -> np.ndarray:
    """
    Perform inference with SparseBoundarySegmenter.
    :param model: The SparseBoundarySegmenter instance to inference with.
    :param image: The image to segment.
    :param device: The device to use; must be the device the model is on.
    :param post_process: Whether to post-process the mask for use.
    :param routing_diagnostic_sums: Optional accumulator for routing diagnostics.
    """
    image_tensor = torch.tensor(np.array(image), dtype=torch.float32).permute(2, 0, 1)
    image_tensor = F.interpolate(
        torch.unsqueeze(image_tensor, 0), IMAGE_SIZE, mode="bilinear").type(torch.float32)
    image_tensor = image_tensor.div(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    image_tensor = (image_tensor - mean) / std
    image_tensor = image_tensor.to(device)

    with (torch.inference_mode(),
          torch.autocast(
              device_type=str(device),
              dtype=torch.bfloat16,
              enabled=USE_AMP)
          ):
        result = model(image_tensor)
    if routing_diagnostic_sums is not None:
        for name in ROUTING_DIAGNOSTIC_NAMES:
            value = result[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a tensor")
            routing_diagnostic_sums[name] = (
                routing_diagnostic_sums.get(name, 0.0) + float(value)
            )
    img_result = (result["logits"][0][0].sigmoid() > 0.5).float()
    # img_result = torch.where(img_result > 0.5, img_result, torch.zeros_like(img_result))
    result_array = img_result.cpu().data.numpy()

    # Norm the prediction
    # re_max = np.max(result_array)
    # re_min = np.min(result_array)
    # result_array = (result_array - re_min) / (re_max - re_min)
    # result_array = np.squeeze(result_array)

    alpha_channel = np.uint8(result_array * 255)
    original_size = image.size if isinstance(image, Image.Image) else image.shape[:2]
    alpha_channel = cv2.resize(alpha_channel, original_size, interpolation=cv2.INTER_LANCZOS4)
    if post_process:
        alpha_channel = cv2.GaussianBlur(alpha_channel, (9, 9), 0)
    return alpha_channel


def paired_files(
        image_dir: str | Path,
        mask_dir: str | Path
) -> list[tuple[Path, Path]]:
    """
    Return image/mask paths paired by filename stem, regardless of extension.
    """
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)

    def files_by_stem(directory: Path) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for path in directory.iterdir():
            if not path.is_file():
                continue
            if path.stem in paths:
                raise ValueError(f"duplicate basename {path.stem!r} in {directory}")
            paths[path.stem] = path
        return paths

    images = files_by_stem(image_dir)
    masks = files_by_stem(mask_dir)
    basenames = sorted(images.keys() & masks.keys())
    if not basenames:
        raise RuntimeError(f"no image/mask pairs found in {image_dir} and {mask_dir}")
    return [(images[basename], masks[basename]) for basename in basenames]


def skin_evaluation_pairs(
    image_dir: str | Path,
    mask_dir: str | Path,
    validation: bool = False,
) -> list[tuple[Path, Path]]:
    """Select 142 sorted skin pairs after the unchanged 1134 training pairs.

    :param image_dir: Skin image directory.
    :param mask_dir: Skin mask directory.
    :param validation: Select validation; otherwise select the following test split.
    :return: Image/mask pairs for the selected split.
    """
    split = slice(1134, 1276) if validation else slice(1276, 1418)
    return paired_files(image_dir, mask_dir)[split]


def main():
    """Main"""
    start = time.perf_counter()
    inference_time: float = 0.0

    if DIS_VALIDATION:
        pairs = paired_files(
            "/home/samuel/ai_data/DIS5K/DIS-VD/im",
            "/home/samuel/ai_data/DIS5K/DIS-VD/gt",
        )
    elif SKIN_DS:
        pairs = skin_evaluation_pairs(
            "/home/samuel/da/skindataset/images",
            "/home/samuel/da/skindataset/masks",
            validation=SKIN_VALIDATION,
        )
    elif DIS_QUICK:
        assert 1 <= DIS_FOLD <= 4, "DIS_FOLD must be in [1, 4]"
        pairs = paired_files(
            f"/home/samuel/ai_data/DIS5K/DIS-TE{DIS_FOLD}/im",
            f"/home/samuel/ai_data/DIS5K/DIS-TE{DIS_FOLD}/gt",
        )
    else:
        pairs = []
        for subset in ("DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"):
            subset_dir = Path("/home/samuel/ai_data/DIS5K") / subset
            pairs.extend(paired_files(subset_dir / "im", subset_dir / "gt"))

    if USE_AMP:
        configure_cuda()
    else:
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    # model = load_checkpoint_model(Path(CHECKPOINT_DIR) / "baseline_dis" / "best.pt")
    model = load_checkpoint_model(Path(CHECKPOINT_DIR) / "best.pt")
    # model = load_checkpoint_model(Path(CHECKPOINT_DIR) / "best_skin.pt")

    # For testing
    # model.config = ModelConfig(max_refine_fraction=0.1875)

    model = model.to(device)
    model.eval()
    if COMPILE_MODEL:
        model = torch.compile(model)

    metric_pool = MetricProcessPool(include_hce=DO_HCE)
    routing_diagnostic_sums: dict[str, float] = {}
    try:
        for image_path, mask_path in tqdm(
                pairs,
                desc="Inferencing",
                total=len(pairs)
        ):
            with Image.open(image_path) as source_image:
                pil_image = source_image.convert("RGB")
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"could not read mask: {mask_path}")

                inference_start = time.perf_counter()
                prediction = inference(
                    model,
                    image=pil_image,
                    device=device,
                    routing_diagnostic_sums=routing_diagnostic_sums,
                )
                inference_time += time.perf_counter() - inference_start
                metric_pool.submit(prediction, mask)
        metric_results = metric_pool.finish()
    except Exception:
        metric_pool.terminate()
        raise

    end = time.perf_counter()

    s_result = float(metric_results["s_measure"])
    f_result = metric_results["f_measure"]
    weighted_f_result = float(metric_results["weighted_f_measure"])
    e_result = metric_results["e_measure"]
    mae_result = float(metric_results["mae"])
    hce_result = float(metric_results["hce"]) if DO_HCE else float("nan")

    print(f"mIoU:     {float(metric_results['iou']):.8f}\n"
          f"mIoU@{IOU_AT:.1f}: {float(metric_results['iou_at']):.8f}\n"
          f"S-measure: {s_result:.8f}\n"
          f"F-measure (adaptive/mean/max): {f_result['adp']:.8f} / "
          f"{np.mean(f_result['curve']):.8f} / {np.max(f_result['curve']):.8f}\n"
          f"Weighted F-measure: {weighted_f_result:.8f}\n"
          f"E-measure (adaptive/mean/max): {e_result['adp']:.8f} / "
          f"{np.mean(e_result['curve']):.8f} / {np.max(e_result['curve']):.8f}\n"
          f"MAE:      {mae_result:.8f}\n"
          f"HCE:      {hce_result:.1f}\n")
    print(f"Time: {end - start:.2f}s")
    print(f"Inference time: {inference_time:.4f}s")
    routing_diagnostics = {
        name: routing_diagnostic_sums[name] / len(pairs)
        for name in ROUTING_DIAGNOSTIC_NAMES
    }
    print(
        "Routing: "
        f"semantic_selected_tiles={routing_diagnostics['semantic_selected_tiles']:.1f} "
        f"final_selected_tiles={routing_diagnostics['final_selected_tiles']:.1f}"
    )

if __name__ == '__main__':
    main()
