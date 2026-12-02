"""Fine-tune only the final tile refiner for high-resolution recurrent inference.

Run ``python train_recurrent.py`` after base training. Settings follow train.py's
module constants. The core retains its checkpoint resolution; only additional
refinement passes see IMAGE_SIZE. Core and recurrent losses are both measured
at IMAGE_SIZE and summed.
Tile replay bounds refiner activation memory on the 12 GB RTX 3060.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import train as base
from data import PairedSegmentationDataset
from evaluate_recurrent import (
    refine_resolution,
    refinement_patches,
    resolution_sizes,
    sample_patches,
)
from losses import FinalPredictionLoss
from model import ModelConfig, SparseBoundarySegmenter


IMAGE_DIR: str = base.IMAGE_DIR
MASK_DIR: str = base.MASK_DIR
EVAL_IMAGE_DIR: str = base.EVAL_IMAGE_DIR
EVAL_MASK_DIR: str = base.EVAL_MASK_DIR
CORE_IMAGE_SIZE: int = 1024
IMAGE_SIZE: int = 4096
BATCH_SIZE: int = 1
EPOCHS: int = 30
LEARNING_RATE: float = 2e-5
NUM_WORKERS: int = base.NUM_WORKERS
TILE_BATCH_SIZE: int = 256
RESOLUTION_STEPS: int = 1
MAX_REFINE_FRACTION: float = 0.1875
CHECKPOINT_DIR: str = "./checkpoints_recurrent/"
LOG_DIR: str = base.LOG_DIR
BASE_CHECKPOINT: str = str(Path(base.CHECKPOINT_DIR) / "best.pt")
RESUME_CHECKPOINT: str | None = None
USE_AMP: bool = base.USE_AMP
COMPILE_REFINER: bool = True
TRAINING_KIND: str = "recurrent_refiner"


def training_settings() -> dict[str, object]:
    """Collect training constants without imported modules.

    :return: Settings shared by run logs and recurrent checkpoints.
    """
    return {
        name: value for name, value in globals().items()
        if name.isupper() and not isinstance(value, ModuleType)
    }


def freeze_base(model: SparseBoundarySegmenter) -> None:
    """Freeze every module except the final tile refiner and disable core dropout.

    :param model: Model to configure for recurrent fine-tuning.
    """
    model.requires_grad_(False)
    model.eval()
    model.refiner.requires_grad_(True)


def checkpoint_path() -> Path:
    """Prefer the previous recurrent best, falling back to the base best.

    :return: Explicit checkpoint or best available default checkpoint.
    """
    if RESUME_CHECKPOINT is not None:
        return Path(RESUME_CHECKPOINT)
    recurrent_best = Path(CHECKPOINT_DIR) / "best.pt"
    return recurrent_best if recurrent_best.is_file() else Path(BASE_CHECKPOINT)


def load_model(path: Path) -> tuple[SparseBoundarySegmenter, dict[str, object]]:
    """Load trusted local training weights without rereading encoder pretraining.

    :param path: Base or recurrent training checkpoint.
    :return: Frozen-base model and checkpoint metadata.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), ModelConfig):
        raise ValueError(f"checkpoint {path} must contain a ModelConfig")
    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise ValueError("checkpoint must contain model weights")
    model = SparseBoundarySegmenter(checkpoint["config"], load_pretrained_encoder=False)
    model.load_state_dict({
        key.removeprefix("_orig_mod."): value
        for key, value in state.items()
        if not key.removeprefix("_orig_mod.").startswith("detail_proposal.")
    }, strict=True)
    freeze_base(model)
    return model, checkpoint


def make_loaders() -> tuple[DataLoader, DataLoader]:
    """Reuse paired augmentation with bounded high-resolution worker prefetch.

    :return: Training and validation loaders, each yielding one image at a time.
    """
    if BATCH_SIZE != 1:
        raise ValueError("recurrent tile sampling requires BATCH_SIZE=1")
    options: dict[str, object] = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
        "persistent_workers": NUM_WORKERS > 0,
    }
    if NUM_WORKERS > 0:
        options["prefetch_factor"] = 1
    training = PairedSegmentationDataset(IMAGE_DIR, MASK_DIR, IMAGE_SIZE, training=True)
    validation = PairedSegmentationDataset(
        EVAL_IMAGE_DIR, EVAL_MASK_DIR, IMAGE_SIZE, training=False
    )
    return (
        DataLoader(training, shuffle=True, **options),
        DataLoader(validation, shuffle=False, **options),
    )


@torch.no_grad()
def core_features(
    model: SparseBoundarySegmenter, image: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the core once and retain its selected refiner inputs for tile replay.

    :param model: Model with a frozen core.
    :param image: Normalized high-resolution image, batch size one.
    :return: Core logits, semantics, context, router, refiner patches, and tile indices.
    """
    core = F.interpolate(
        image, size=(model.config.image_size, model.config.image_size),
        mode="bilinear", align_corners=False,
    )
    features = model.encoder(core)
    _, coarse, router, decoded, _ = model.decoder(
        features, model.config.output_tile_size // model.config.patch_stride
    )
    captured: list[torch.Tensor] = []

    def capture_inputs(module: torch.nn.Module, args: tuple[object, ...]) -> None:
        if not isinstance(args[0], torch.Tensor):
            raise TypeError("refiner input must be a tensor")
        captured.append(args[0])

    hook = model.refiner.register_forward_pre_hook(capture_inputs)
    try:
        logits, _, indices, _ = model._refine(
            model.detail_stem(core), decoded, features[-1], coarse, router, None
        )
    finally:
        hook.remove()
    return (
        logits, model.semantic_proj(decoded), model.context_proj(features[-1]),
        router, captured[0], indices.flatten(),
    )


def prediction_gradient(
    logits: torch.Tensor,
    mask: torch.Tensor,
    criterion: FinalPredictionLoss,
    training: bool,
) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
    """Measure a complete prediction at training resolution and get its loss gradient.

    :param logits: Detached prediction at its working resolution.
    :param mask: Full training-resolution target.
    :param criterion: Shared full-image prediction loss.
    :param training: Whether to differentiate with respect to the prediction.
    :return: Working-resolution gradient and detached full-image loss components.
    """
    with torch.set_grad_enabled(training):
        prediction = logits.detach().float().requires_grad_(training)
        full_logits = F.interpolate(
            prediction, size=mask.shape[-2:], mode="bilinear", align_corners=False
        )
        loss, components = criterion(full_logits, mask)
        gradient = torch.autograd.grad(loss, prediction)[0] if training else None
    return gradient, {name: value.detach() for name, value in components.items()}


def replay_tiles(
    model: SparseBoundarySegmenter,
    patches: torch.Tensor,
    gradient: torch.Tensor,
    selected: torch.Tensor,
    size: int,
) -> None:
    """Backpropagate a full-image loss gradient through one refiner tile batch.

    :param model: Model with a trainable refiner.
    :param patches: Detached refiner inputs matching selected tiles.
    :param gradient: Full-image loss gradient at the pass's working resolution.
    :param selected: Flattened selected tile indices.
    :param size: Pass's working resolution.
    """
    tile = model.config.output_tile_size
    with torch.no_grad():
        tile_gradient = sample_patches(gradient, selected, size, tile, 0)
    with torch.enable_grad():
        corrections = model.refiner(patches, model.config.refine_halo)
        corrections.backward(tile_gradient.to(corrections.dtype))


def run_image(
    model: SparseBoundarySegmenter,
    image: torch.Tensor,
    mask: torch.Tensor,
    criterion: FinalPredictionLoss,
    *,
    training: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sum core and recurrent losses at training resolution and replay tile gradients.

    The caller zeros gradients and steps once after both passes. Recurrent inputs
    are detached, so each pass directly supervises the shared final refiner without
    retaining a graph through the frozen core or earlier refinement passes.

    :param model: Model whose only trainable parameters belong to its refiner.
    :param image: Normalized RGB tensor of shape [1, 3, IMAGE_SIZE, IMAGE_SIZE].
    :param mask: Corresponding training-resolution target tensor.
    :param criterion: Shared base-training full-image final prediction loss.
    :param training: Whether to backpropagate both passes' losses.
    :return: Detached final logits and summed full-image loss metrics.
    """
    size = image.shape[-1]
    if image.shape != (1, 3, size, size) or mask.shape != (1, 1, size, size):
        raise ValueError("expected one square image and a matching single-channel mask")
    if not 0.0 < MAX_REFINE_FRACTION <= 1.0 or TILE_BATCH_SIZE < 1:
        raise ValueError("require a positive refine fraction <= 1 and tile batch size")
    tile = model.config.output_tile_size
    sizes = resolution_sizes(model.config.image_size, size, RESOLUTION_STEPS, tile)
    logits, semantic, context, router, core_patches, core_indices = core_features(model, image)
    gradient, metric_sums = prediction_gradient(logits, mask, criterion, training)
    metrics = {"core_loss": float(metric_sums["final_loss"])}
    selected_count = core_indices.numel()
    if gradient is not None:
        for offset in range(0, selected_count, TILE_BATCH_SIZE):
            selected = core_indices[offset:offset + TILE_BATCH_SIZE]
            replay_tiles(model, core_patches[offset:offset + TILE_BATCH_SIZE], gradient,
                         selected, model.config.image_size)
    del core_patches, gradient
    for working_size in sizes:
        routing_masks: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            inherited = F.interpolate(
                logits, size=(working_size, working_size), mode="bilinear", align_corners=False
            )
            updated, count = refine_resolution(
                model, image, logits, semantic, context, router, working_size,
                MAX_REFINE_FRACTION, TILE_BATCH_SIZE, routing_masks,
            )
        gradient, components = prediction_gradient(updated, mask, criterion, training)
        metrics[f"pass_{working_size}_loss"] = float(components["final_loss"])
        for name, value in components.items():
            metric_sums[name] += value
        if gradient is not None:
            with torch.no_grad():
                rgb = F.interpolate(
                    image, size=working_size, mode="bilinear", align_corners=False
                )
                indices = routing_masks["selected_tile_mask"].flatten().nonzero().flatten()
            for selected in indices.split(TILE_BATCH_SIZE):
                with torch.no_grad():
                    patches = refinement_patches(
                        model, rgb, inherited, semantic, context, selected, working_size
                    )
                replay_tiles(model, patches, gradient, selected, working_size)
            del gradient, patches, rgb
        logits = updated
        selected_count += count
    metrics.update({name: float(value) for name, value in metric_sums.items()})
    metrics["selected_tiles"] = float(selected_count)
    return logits, metrics


def run_epoch(
    model: SparseBoundarySegmenter,
    loader: DataLoader,
    device: torch.device,
    criterion: FinalPredictionLoss,
    optimizer: AdamW | None = None,
) -> dict[str, float]:
    """Train or validate with both full-image pass losses and final binary metrics.

    :param model: Frozen-base segmentation model.
    :param loader: Single-image data loader.
    :param device: Model device.
    :param criterion: Final prediction loss at the training resolution for every pass.
    :param optimizer: Refiner optimizer, or None for validation.
    :return: Mean summed pass losses and dataset-wide final IoU and Dice.
    """
    model.eval()
    model.refiner.train(optimizer is not None)
    sums: dict[str, float] = {}
    counts = torch.zeros(4, device=device, dtype=torch.float64)
    batches = 0
    progress = tqdm(loader, desc="Training" if optimizer is not None else "Validation")
    for image, mask in progress:
        image = image.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=USE_AMP):
            logits, metrics = run_image(
                model, image, mask, criterion, training=optimizer is not None
            )
        if optimizer is not None:
            torch.nn.utils.clip_grad_norm_(model.refiner.parameters(), base.GRAD_CLIP_NORM)
            optimizer.step()
        with torch.no_grad():
            prediction, target = logits >= 0, mask >= 0.5
            counts += torch.stack((
                (prediction & target).sum(), (prediction | target).sum(),
                prediction.sum(), target.sum(),
            ))
        for name, value in metrics.items():
            sums[name] = sums.get(name, 0.0) + value
        batches += 1
        progress.set_postfix(loss=f"{metrics['final_loss']:.4f}")
    if batches == 0:
        raise ValueError("data loader produced no batches")
    result = {name: value / batches for name, value in sums.items()}
    intersection, union, predicted, targeted = counts.tolist()
    result.update(loss=result["final_loss"], iou=intersection / max(union, 1e-8),
                  dice=2 * intersection / max(predicted + targeted, 1e-8))
    return result


def main() -> None:
    """Resume the previous best and save evaluator-compatible full-model checkpoints."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for recurrent fine-tuning")
    if USE_AMP and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support is required when USE_AMP=True")
    base.configure_cuda()
    torch.manual_seed(base.SEED)
    device = torch.device("cuda")
    path = checkpoint_path()
    model, checkpoint = load_model(path)
    if model.config.image_size != CORE_IMAGE_SIZE:
        raise ValueError(f"require a {CORE_IMAGE_SIZE}-pixel core checkpoint")
    model = model.to(device)
    resolution_sizes(model.config.image_size, IMAGE_SIZE, RESOLUTION_STEPS,
                     model.config.output_tile_size)
    settings = training_settings()
    optimizer = AdamW(
        [{"params": model.refiner.parameters(), "name": "refiner", "lr": LEARNING_RATE,
          "weight_decay": base.DECODER_WEIGHT_DECAY}],
        betas=(0.9, 0.95), fused=True,
    )
    start_epoch, global_step = 0, 0
    best_iou = float("-inf")
    if checkpoint.get("training_kind") == TRAINING_KIND:
        previous_settings = checkpoint["recurrent_settings"]
        for key in ("IMAGE_SIZE", "RESOLUTION_STEPS", "MAX_REFINE_FRACTION"):
            if previous_settings[key] != settings[key]:
                raise ValueError(
                    f"resumed {key} differs; set RESUME_CHECKPOINT=BASE_CHECKPOINT for a new run"
                )
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best_iou = float(checkpoint["best_evaluation_iou"])
    del checkpoint
    train_loader, evaluation_loader = make_loaders()
    criterion = FinalPredictionLoss(
        bce_weight=base.FINAL_BCE_WEIGHT, iou_weight=base.FINAL_IOU_WEIGHT,
        ssim_weight=base.FINAL_SSIM_WEIGHT, iou_smooth=base.IOU_SMOOTH,
        ssim_window_size=base.SSIM_WINDOW_SIZE, ssim_sigma=base.SSIM_SIGMA,
    ).to(device)
    logger = base.create_run_logger(model.config, optimizer, start_epoch, overrides={
        **settings, "RESOLVED_CHECKPOINT": str(path), "GRAD_ACCUM_STEPS": 1,
        "LOSS_SCOPE": (
            "sum of core and recurrent full-image losses at IMAGE_SIZE; detached pass inputs"
        ),
    })
    output_dir = Path(CHECKPOINT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {path}; core={model.config.image_size}, output={IMAGE_SIZE}")
    print(f"Trainable refiner parameters: {sum(p.numel() for p in model.refiner.parameters()):,}")
    if COMPILE_REFINER:
        model.refiner = torch.compile(model.refiner, dynamic=True)
    for epoch in range(start_epoch, EPOCHS):
        training = run_epoch(model, train_loader, device, criterion, optimizer)
        global_step += len(train_loader)
        evaluation = run_epoch(model, evaluation_loader, device, criterion)
        logger.log_epoch(epoch, global_step, training, evaluation,
                         {group["name"]: group["lr"] for group in optimizer.param_groups})
        print(f"epoch={epoch:03d} train_loss={training['loss']:.4f} "
              f"eval_loss={evaluation['loss']:.4f} eval_iou={evaluation['iou']:.4f} "
              f"eval_dice={evaluation['dice']:.4f}")
        improved = evaluation["iou"] > best_iou
        best_iou = max(best_iou, evaluation["iou"])
        state = {
            key.replace("refiner._orig_mod.", "refiner."): value
            for key, value in model.state_dict().items()
        }
        checkpoint = {
            "model": state, "optimizer": optimizer.state_dict(), "config": model.config,
            "epoch": epoch, "global_step": global_step, "evaluation": evaluation,
            "best_evaluation_iou": best_iou, "training_kind": TRAINING_KIND,
            "recurrent_settings": settings,
        }
        torch.save(checkpoint, output_dir / "latest.pt")
        if improved:
            torch.save(checkpoint, output_dir / "best.pt")
            print("Saved new best recurrent checkpoint")


if __name__ == "__main__":
    main()
