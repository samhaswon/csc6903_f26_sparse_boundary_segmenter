from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data import PairedSegmentationDataset
from detail_initialization import load_detail_initialization
from gradient_clipping import clip_model_gradients
from joint_refinement import JointRefinementConfig
from lr_schedule import DelayedCosine, create_scheduler, lr_metrics
from losses import (
    FinalPredictionLoss,
    RefinementFocusedLoss,
    area_target,
    make_route_target,
    segmentation_loss,
)
from model import EncoderArchitecture, ModelConfig, SparseBoundarySegmenter
from routing_supervision import (
    RoutingSupervisionConfig,
    candidate_supervision,
    finalize_routing_metrics,
    restore_routing_config,
)
from training_logs import TrainingRunLogger


# Global training parameters.
IMAGE_DIR = "/media/500gbssd/Temp/rembg-trainer-cuda/images/"
MASK_DIR = "/media/500gbssd/Temp/rembg-trainer-cuda/masks/"
EVAL_IMAGE_DIR = "/media/500gbssd/Temp/rembg-trainer-cuda/eval_images/"
EVAL_MASK_DIR = "/media/500gbssd/Temp/rembg-trainer-cuda/eval_masks/"

# IMAGE_DIR = "/media/500gbssd/Temp/sparse_boundary_segmenter/DIS-TR/im"
# MASK_DIR = "/media/500gbssd/Temp/sparse_boundary_segmenter/DIS-TR/gt"
# EVAL_IMAGE_DIR = "/media/500gbssd/Temp/sparse_boundary_segmenter/DIS-VD/im"
# EVAL_MASK_DIR = "/media/500gbssd/Temp/sparse_boundary_segmenter/DIS-VD/gt"

IMAGE_SIZE = 1024
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 1
EPOCHS = 100
LEARNING_RATE = 2e-4
ENCODER_LEARNING_RATE = 1e-5
LR_DECAY_START_EPOCH: int | None = 20  # None keeps constant learning rates.
LR_MIN_FACTOR = 0.1
PRETRAINED_ENCODER = True
ENCODER_ARCHITECTURE = EncoderArchitecture.SWINV2_TINY
PRETRAINED_WEIGHTS_PATH: str | None = None
FREEZE_ENCODER_EPOCHS = 5
UNFREEZE_STAGE4_EPOCH = 5
UNFREEZE_STAGE3_EPOCH = 10
UNFREEZE_ALL = 100
RESUME_CHECKPOINT: str | None = None
INITIALIZE_CHECKPOINT: str | None = None
EXPANDED_NATIVE_DETAIL = True
NATIVE_DETAIL_CHANNELS = 32
P128_MIXING = True
P128_MIXING_CHECKPOINT = True
P32_ATTENTION_DIM = 256
P256_CROSS_ATTENTION = False
ENCODER_WEIGHT_DECAY = 0.01
DECODER_WEIGHT_DECAY = 0.05
NUM_WORKERS = 4
CHECKPOINT_DIR = "./checkpoints_skin/"
LOG_DIR = "./logs/"
ROUTER_LOSS_WEIGHT = 0.25
ROUTER_GRADIENT_MODE: str = "utility_detached"
UTILITY_START_EPOCH = 10
UTILITY_FULL_EPOCH = 20
UTILITY_FINAL_WEIGHT = 0.80
PRIMARY_REFINEMENT_TILES = 128
AUX_REFINEMENT_TILES = 128
AUX_REFINEMENT_LOSS_WEIGHT = 0.1
AUX_REFINEMENT_CHUNK_SIZE = 32
UTILITY_EXPLORATION_TILES = AUX_REFINEMENT_TILES
SIDE_LOSS_WEIGHTS = (0.30, 0.25, 0.20, 0.30)
SOFT_SIDE_TARGETS = (True, True, False, False)
SIDE_ERROR_WEIGHT = 3.0
FINAL_BCE_WEIGHT = 1.0
FINAL_IOU_WEIGHT = 0.5
FINAL_SSIM_WEIGHT = 0.25
REFINEMENT_LOSS_WEIGHT = 0.5
REFINEMENT_BCE_WEIGHT = 1.0
REFINEMENT_SSIM_WEIGHT = 0.5
BOUNDARY_RADIUS = 4
REFINEMENT_REGION_DILATION = 8
IOU_SMOOTH = 1.0
SSIM_WINDOW_SIZE = 11
SSIM_SIGMA = 1.5
GRAD_CLIP_NORM = 1.0
GRAD_CLIP_MODE = "separate_router"
COMPILE_MODEL = False
USE_AMP = False
SEED = 1337


def create_run_logger(
    config: ModelConfig,
    optimizer: AdamW,
    start_epoch: int,
    world_size: int = 1,
    overrides: dict[str, object] | None = None,
    routing_settings: RoutingSupervisionConfig | None = None,
    joint_settings: JointRefinementConfig | None = None,
) -> TrainingRunLogger:
    """Save the effective model, training, and optimizer configuration.

    :param config: Model configuration, including resumed checkpoint settings.
    :param optimizer: Optimizer after any resume state has been restored.
    :param start_epoch: First epoch of this invocation.
    :param world_size: Number of training processes.
    :param overrides: Training constants overridden by the distributed entry point.
    :param routing_settings: Effective saved utility settings for joint training.
    :param joint_settings: Independent primary and auxiliary training budgets.
    :return: Logger for a newly created run folder.
    """
    settings = {name: value for name, value in globals().items() if name.isupper()}
    settings.update(overrides or {})
    if routing_settings is not None:
        settings.update({"UTILITY_START_EPOCH": routing_settings.start_epoch,
                         "UTILITY_FULL_EPOCH": routing_settings.full_epoch,
                         "UTILITY_FINAL_WEIGHT": routing_settings.final_weight,
                         "UTILITY_EXPLORATION_TILES": routing_settings.exploration_tiles})
    if joint_settings is not None:
        settings.update({"PRIMARY_REFINEMENT_TILES": joint_settings.primary_tiles,
                         "AUX_REFINEMENT_TILES": joint_settings.auxiliary_tiles,
                         "AUX_REFINEMENT_LOSS_WEIGHT": joint_settings.auxiliary_loss_weight,
                         "AUX_REFINEMENT_CHUNK_SIZE": joint_settings.auxiliary_chunk_size})
    logger = TrainingRunLogger(
        str(settings["LOG_DIR"]),
        {
            "model": asdict(config),
            "training": settings,
            "world_size": world_size,
            "start_epoch": start_epoch,
            "routing_supervision": asdict(routing_settings) if routing_settings else None,
            "joint_refinement": asdict(joint_settings) if joint_settings else None,
            "effective_batch_size": int(settings["BATCH_SIZE"]) * world_size * GRAD_ACCUM_STEPS,
            "optimizer": {
                "type": type(optimizer).__name__,
                "parameter_groups": [
                    {name: value for name, value in group.items() if name != "params"}
                    for group in optimizer.param_groups
                ],
            },
        },
    )
    print(f"Training logs: {logger.run_dir}")
    return logger


def routing_config(checkpoint: dict | None = None) -> RoutingSupervisionConfig:
    """Restore effective utility settings, using constants for fresh or legacy runs.

    :param checkpoint: Optional resumed full-model checkpoint.
    """
    return restore_routing_config(checkpoint, RoutingSupervisionConfig(
        UTILITY_START_EPOCH, UTILITY_FULL_EPOCH, UTILITY_EXPLORATION_TILES,
        UTILITY_FINAL_WEIGHT,
    ))


def joint_refinement_config(checkpoint: dict | None = None) -> JointRefinementConfig:
    """Restore joint settings, using current constants for older checkpoints.

    :param checkpoint: Optional resumed checkpoint with independent training budgets.
    """
    settings = checkpoint.get("joint_refinement") if checkpoint else None
    if settings is not None:
        return JointRefinementConfig(**settings)
    return JointRefinementConfig(PRIMARY_REFINEMENT_TILES, AUX_REFINEMENT_TILES,
                                AUX_REFINEMENT_LOSS_WEIGHT, AUX_REFINEMENT_CHUNK_SIZE)


def resumed_best_iou(checkpoint: dict, primary_tiles: int, native_tiles: int) -> float:
    """Keep best-IoU statistics only when the evaluated tile budget is comparable.

    :param checkpoint: Resumed checkpoint with optional evaluation metrics.
    :param primary_tiles: Current primary validation budget.
    :param native_tiles: Saved model's default inference budget for older checkpoints.
    """
    evaluation = checkpoint.get("evaluation")
    if not isinstance(evaluation, dict):
        return float("-inf")
    previous_tiles = evaluation.get("primary_refinement_tiles", native_tiles)
    if previous_tiles != primary_tiles:
        print(f"Reset best IoU: prior evaluation K={previous_tiles}, current K={primary_tiles}")
        return float("-inf")
    return float(evaluation.get("iou", float("-inf")))


def encoder_stages_for_epoch(epoch: int) -> tuple[int, ...]:
    """Return zero-based encoder stages that should be trainable at an epoch."""
    if epoch < FREEZE_ENCODER_EPOCHS:
        return ()
    if epoch >= UNFREEZE_ALL:
        return (0, 1, 2, 3)
    if epoch >= UNFREEZE_STAGE3_EPOCH:
        return (2, 3)
    if epoch >= UNFREEZE_STAGE4_EPOCH:
        return (3,)
    return ()


def compile_training_model(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """Compile a fresh autograd graph for the model's current trainable parameters.

    :param model: Uncompiled model, optionally wrapped in DDP.
    :param enabled: Whether to reset compiler caches and enable compilation.
    :return: Compiled wrapper, or the original model when compilation is disabled.
    """
    if not enabled:
        return model
    torch.compiler.reset()
    return torch.compile(model)


def report_model_diagnostics(
    model: SparseBoundarySegmenter,
    optimizer: AdamW,
    device: torch.device,
) -> None:
    """Print pretrained loading, pyramid shape, parameter, and LR diagnostics."""
    loaded, missing, unexpected = model.encoder.load_diagnostics
    print(f"Pretrained {EncoderArchitecture(model.config.encoder_architecture).value} weights: "
          f"{model.encoder.pretrained_path}")
    print(f"Pretrained keys: loaded={loaded} missing={missing} unexpected={unexpected}")
    was_training = model.encoder.training
    model.encoder.eval()
    try:
        with torch.inference_mode():
            sample = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
            feature_shapes = [tuple(feature.shape) for feature in model.encoder(sample)]
    finally:
        model.encoder.train(was_training)
    print(f"Encoder feature shapes for {IMAGE_SIZE}x{IMAGE_SIZE}: {feature_shapes}")
    trainable = sum(parameter.numel() for parameter in model.encoder.parameters()
                    if parameter.requires_grad)
    frozen = sum(parameter.numel() for parameter in model.encoder.parameters()
                 if not parameter.requires_grad)
    decoder = sum(
        parameter.numel() for name, parameter in model.named_parameters()
        if not name.startswith("encoder.")
    )
    print(f"Encoder parameters: trainable={trainable:,} frozen={frozen:,}")
    print(f"Decoder/router/refiner/new parameters: {decoder:,}")
    print(
        f"Learning rates: decoder={optimizer.param_groups[0]['lr']:.2e} "
        f"encoder={optimizer.param_groups[1]['lr']:.2e}"
    )


def semantic_gate_diagnostics(outputs: dict[str, torch.Tensor | list[torch.Tensor]]) -> dict[str, float]:
    gates = outputs["semantic_gates"]
    if not isinstance(gates, list) or len(gates) != 3 or not all(
        isinstance(gate, torch.Tensor) for gate in gates
    ):
        raise TypeError("semantic_gates must contain gate64, gate128, and gate256")

    metrics: dict[str, float] = {}
    for name, gate in zip(("64", "128", "256"), gates, strict=True):
        metrics[f"gate{name}_mean"] = float(gate.detach().mean())
        for threshold in (0.75, 0.50, 0.25):
            metrics[f"gate{name}_lt_{threshold:.2f}"] = float((gate.detach() < threshold).float().mean())
    return metrics


def is_validation_diagnostic(name: str) -> bool:
    """Return whether a batch metric is retained in validation summaries.

    :param name: Batch metric name.
    :return: Whether validation should accumulate the metric.
    """
    return name.startswith(
        (
            "final_",
            "localized_",
            "refinement_",
            "ssim_region_",
            "side_",
            "router",
            "total",
            "gate",
            "detail",
            "predicted_detail",
            "unique_",
            "routing_",
            "semantic_",
            "final_selected_tiles",
            "primary_refinement_",
            "auxiliary_",
        )
    )


def configure_cuda() -> None:
    torch.set_float32_matmul_precision("medium")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def make_loaders() -> tuple[DataLoader, DataLoader]:
    training_dataset = PairedSegmentationDataset(
        IMAGE_DIR,
        MASK_DIR,
        IMAGE_SIZE,
        training=True,
    )
    evaluation_dataset = PairedSegmentationDataset(
        EVAL_IMAGE_DIR,
        EVAL_MASK_DIR,
        IMAGE_SIZE,
        training=False,
    )

    loader_args = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
        "persistent_workers": NUM_WORKERS > 0,
    }
    train_loader = DataLoader(
        training_dataset,
        shuffle=True,
        drop_last=True,
        **loader_args,
    )
    evaluation_loader = DataLoader(
        evaluation_dataset,
        shuffle=False,
        drop_last=False,
        **loader_args,
    )
    return train_loader, evaluation_loader


def compute_loss(
    outputs: dict[str, torch.Tensor | list[torch.Tensor]],
    mask: torch.Tensor,
    tile_size: int,
    final_prediction_loss: FinalPredictionLoss,
    refinement_focused_loss: RefinementFocusedLoss,
    epoch: int = 0,
    routing_settings: RoutingSupervisionConfig | None = None,
    joint_settings: JointRefinementConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    final_logits = outputs["logits"]
    if not isinstance(final_logits, torch.Tensor):
        raise TypeError("logits must be a tensor")
    total, final_components = final_prediction_loss(final_logits, mask)
    metrics = {name: float(value.detach()) for name, value in final_components.items()}

    coarse_logits = outputs["coarse_logits"]
    refined_mask = outputs["refined_mask"]
    if not isinstance(coarse_logits, torch.Tensor) or not isinstance(refined_mask, torch.Tensor):
        raise TypeError("coarse_logits and refined_mask must be tensors")
    refinement_loss, refinement_components = refinement_focused_loss(
        final_logits, mask, coarse_logits, refined_mask
    )
    total = total + REFINEMENT_LOSS_WEIGHT * refinement_loss
    metrics.update({name: float(value.detach()) for name, value in refinement_components.items()})
    metrics["refinement_contribution"] = REFINEMENT_LOSS_WEIGHT * metrics["refinement_loss"]
    metrics["final_global_loss"] = metrics["final_loss"]
    metrics["final_loss"] = float(total.detach())

    joint = joint_settings or joint_refinement_config()
    metrics.update({"primary_refinement_tiles": float(outputs.get(
        "selected_tile_indices", mask.new_empty(mask.shape[0], 0)).shape[1]),
        "auxiliary_refinement_tiles": 0.0, "auxiliary_refinement_loss": 0.0,
        "auxiliary_refinement_contribution": 0.0,
        "auxiliary_near_rank_tiles": 0.0, "auxiliary_far_rank_tiles": 0.0})
    if "auxiliary_logits" in outputs:
        auxiliary_loss, auxiliary_components = refinement_focused_loss(
            outputs["auxiliary_logits"], mask, coarse_logits.detach(),
            outputs["auxiliary_refined_mask"])
        total = total + joint.auxiliary_loss_weight * auxiliary_loss
        metrics["auxiliary_refinement_tiles"] = float(outputs["auxiliary_tile_indices"].shape[1])
        for label, name in enumerate(("near", "far")):
            metrics[f"auxiliary_{name}_rank_tiles"] = float(
                (outputs["exploration_strata"] == label).sum(dim=1).float().mean())
        metrics["auxiliary_refinement_loss"] = float(auxiliary_loss.detach())
        metrics["auxiliary_refinement_contribution"] = (
            joint.auxiliary_loss_weight * metrics["auxiliary_refinement_loss"])
        metrics.update({f"auxiliary_{name}": float(value.detach())
                        for name, value in auxiliary_components.items()})

    side_logits = outputs["side_logits"]
    if not isinstance(side_logits, list):
        raise TypeError("side_logits must be a list")
    for index, (side, weight, use_soft_target) in enumerate(
        zip(side_logits, SIDE_LOSS_WEIGHTS, SOFT_SIDE_TARGETS, strict=True)
    ):
        target = area_target(mask, side.shape[-2:])
        if not use_soft_target:
            target = (target >= 0.5).to(target.dtype)

        error_weight = None
        if index:
            previous_logits = torch.nn.functional.interpolate(
                side_logits[index - 1].detach(),
                size=side.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            previous_error = (previous_logits.sigmoid() - target).abs().detach()
            error_weight = 1.0 + SIDE_ERROR_WEIGHT * previous_error
        loss = segmentation_loss(side, target, error_weight)
        total = total + weight * loss
        metrics[f"side_{index}"] = float(loss.detach())
        metrics[f"side_{index}_contribution"] = weight * metrics[f"side_{index}"]

    router_logits = outputs.get("boundary_router_logits", outputs["router_logits"])
    if not isinstance(router_logits, torch.Tensor):
        raise TypeError("router_logits must be a tensor")
    route_target = make_route_target(mask, tile_size).float()
    boundary_router_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        router_logits,
        route_target,
        pos_weight=torch.tensor(4.0, device=router_logits.device),
    )
    settings = routing_settings or routing_config()
    alpha = settings.alpha(epoch)
    utility_router_loss, routing_metrics = candidate_supervision(
        outputs, mask, tile_size, enabled=alpha > 0,
    )
    if alpha == 0:
        router_loss = boundary_router_loss
    elif alpha == 1:
        router_loss = utility_router_loss
    else:
        router_loss = (1.0 - alpha) * boundary_router_loss + alpha * utility_router_loss
    total = total + ROUTER_LOSS_WEIGHT * router_loss
    metrics["router"] = float(router_loss.detach())
    metrics["router_contribution"] = ROUTER_LOSS_WEIGHT * metrics["router"]
    metrics.update(routing_metrics)
    metrics["routing_utility_alpha"] = alpha
    metrics["routing_boundary_weight"] = 1.0 - alpha
    metrics["routing_utility_weight"] = alpha
    metrics["routing_boundary_loss"] = float(boundary_router_loss.detach())
    metrics["routing_utility_loss"] = float(utility_router_loss.detach())
    metrics["routing_boundary_weighted_loss"] = (
        (1.0 - alpha) * metrics["routing_boundary_loss"])
    metrics["routing_utility_weighted_loss"] = alpha * metrics["routing_utility_loss"]
    metrics["routing_boundary_contribution"] = (
        ROUTER_LOSS_WEIGHT * metrics["routing_boundary_weighted_loss"])
    metrics["routing_utility_contribution"] = (
        ROUTER_LOSS_WEIGHT * metrics["routing_utility_weighted_loss"])

    for name in (
        "semantic_selected_tiles",
        "final_selected_tiles",
    ):
        value = outputs[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        metrics[name] = float(value.detach())
    metrics.update(semantic_gate_diagnostics(outputs))
    metrics["total"] = float(total.detach())
    return total, metrics


def validate(
    model: SparseBoundarySegmenter,
    loader: DataLoader,
    device: torch.device,
    final_prediction_loss: FinalPredictionLoss,
    refinement_focused_loss: RefinementFocusedLoss,
    epoch: int = 0,
    routing_settings: RoutingSupervisionConfig | None = None,
    joint_settings: JointRefinementConfig | None = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    stage_names = ("32", "64", "128", "256", "final")
    intersections = {name: 0.0 for name in stage_names}
    unions = {name: 0.0 for name in stage_names}
    predicted_pixels = 0.0
    target_pixels = 0.0
    recovery_corrected = {"32->64": 0.0, "64->128": 0.0, "128->256": 0.0, "256->final": 0.0}
    recovery_candidates = dict.fromkeys(recovery_corrected, 0.0)
    diagnostic_metric_sums: dict[str, float] = {}
    batches = 0

    progress = tqdm(loader, desc="Validation", unit="batch", leave=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
        for image, mask in progress:
            image = image.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            if joint_settings is None:
                outputs = model(image)
            else:
                outputs = model(image, primary_tiles=joint_settings.primary_tiles)
            loss, batch_metrics = compute_loss(
                outputs, mask, model.config.output_tile_size,
                final_prediction_loss, refinement_focused_loss,
                epoch, routing_settings,
            )
            logits = outputs["logits"]
            if not isinstance(logits, torch.Tensor):
                raise TypeError("logits must be a tensor")

            prediction = logits >= 0.0
            target = mask >= 0.5
            stage_predictions: list[torch.Tensor] = []
            side_logits = outputs["side_logits"]
            if not isinstance(side_logits, list) or len(side_logits) != 4:
                raise TypeError("side_logits must contain P32, P64, P128, and P256")
            for name, side in zip(stage_names[:-1], side_logits, strict=True):
                stage_prediction = torch.nn.functional.interpolate(
                    side,
                    size=mask.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ) >= 0.0
                stage_predictions.append(stage_prediction)
                intersections[name] += float((stage_prediction & target).sum())
                unions[name] += float((stage_prediction | target).sum())
            intersections["final"] += float((prediction & target).sum())
            unions["final"] += float((prediction | target).sum())
            for name, previous, current in zip(
                recovery_corrected,
                stage_predictions,
                stage_predictions[1:] + [prediction],
                strict=True,
            ):
                previous_wrong = previous != target
                recovery_candidates[name] += float(previous_wrong.sum())
                recovery_corrected[name] += float((previous_wrong & (current == target)).sum())
            predicted_pixels += float(prediction.sum())
            target_pixels += float(target.sum())
            total_loss += float(loss)
            for name, value in batch_metrics.items():
                if is_validation_diagnostic(name):
                    diagnostic_metric_sums[name] = (
                        diagnostic_metric_sums.get(name, 0.0) + value
                    )
            batches += 1
            progress.set_postfix(loss=f"{float(loss):.4f}")

    model.train()
    epsilon = 1e-8
    iou = intersections["final"] / max(unions["final"], epsilon)
    dice = (2.0 * intersections["final"]) / max(predicted_pixels + target_pixels, epsilon)
    metrics = {
        "loss": total_loss / max(1, batches),
        "iou": iou,
        "dice": dice,
    }
    metrics.update({f"iou{name}": intersections[name] / max(unions[name], epsilon) for name in stage_names})
    metrics.update(
        {
            f"recovery_{name}": recovery_corrected[name] / max(recovery_candidates[name], epsilon)
            for name in recovery_corrected
        }
    )
    metrics.update(
        {
            name: value / max(1, batches)
            for name, value in diagnostic_metric_sums.items()
        }
    )
    finalize_routing_metrics(metrics)
    return metrics


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training configuration")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required by this training configuration")

    if COMPILE_MODEL and USE_AMP:
        configure_cuda()
    else:
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    resume_path = Path(RESUME_CHECKPOINT) if RESUME_CHECKPOINT is not None else None
    if resume_path is not None and INITIALIZE_CHECKPOINT is not None:
        raise ValueError("choose either resume or weight-only initialization")
    resume_checkpoint = None
    if resume_path is not None:
        resume_checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not isinstance(resume_checkpoint, dict):
            raise ValueError(f"resume checkpoint {resume_path} is not a mapping")
        config = resume_checkpoint.get("config")
        if not isinstance(config, ModelConfig):
            raise ValueError("resume checkpoint does not contain a ModelConfig")
    else:
        config = ModelConfig(
            image_size=IMAGE_SIZE,
            pretrained_encoder=PRETRAINED_ENCODER,
            pretrained_weights_path=PRETRAINED_WEIGHTS_PATH,
            encoder_architecture=ENCODER_ARCHITECTURE,
            expanded_native_detail=EXPANDED_NATIVE_DETAIL,
            native_detail_channels=NATIVE_DETAIL_CHANNELS,
            p32_attention_dim=P32_ATTENTION_DIM,
            p256_cross_attention=P256_CROSS_ATTENTION,
            p128_mixing=P128_MIXING,
            p128_mixing_checkpoint=P128_MIXING_CHECKPOINT,
        )
    joint_settings = joint_refinement_config(resume_checkpoint)
    routing_settings = replace(routing_config(resume_checkpoint),
                               exploration_tiles=joint_settings.active_auxiliary_tiles)
    if INITIALIZE_CHECKPOINT is not None:
        model = load_detail_initialization(
            Path(INITIALIZE_CHECKPOINT), expanded=EXPANDED_NATIVE_DETAIL,
            internal_channels=NATIVE_DETAIL_CHANNELS, p128_mixing=P128_MIXING,
            p128_checkpoint=P128_MIXING_CHECKPOINT,
            p256_cross_attention=P256_CROSS_ATTENTION,
            p32_attention_dim=P32_ATTENTION_DIM).to(device)
        print(f"Initialized model from {INITIALIZE_CHECKPOINT}; optimizer starts fresh")
    else:
        model = SparseBoundarySegmenter(
            config,
            load_pretrained_encoder=resume_checkpoint is None,
        ).to(device)
    config = model.config
    if resume_checkpoint is not None:
        state_dict = resume_checkpoint.get("model")
        if not isinstance(state_dict, dict):
            raise ValueError("resume checkpoint does not contain a model state dictionary")
        clean_state = {
            key.removeprefix("_orig_mod."): value
            for key, value in state_dict.items()
            if not key.removeprefix("_orig_mod.").startswith("detail_proposal.")
        }
        model.load_state_dict(clean_state, strict=True)
        print(f"Resuming full model from {resume_path}; pretrained file was not reloaded")
    model.encoder.set_trainable_stages(())
    final_prediction_loss = FinalPredictionLoss(
        bce_weight=FINAL_BCE_WEIGHT,
        iou_weight=FINAL_IOU_WEIGHT,
        ssim_weight=FINAL_SSIM_WEIGHT,
        iou_smooth=IOU_SMOOTH,
        ssim_window_size=SSIM_WINDOW_SIZE,
        ssim_sigma=SSIM_SIGMA,
    ).to(device)
    refinement_focused_loss = RefinementFocusedLoss(
        bce_weight=REFINEMENT_BCE_WEIGHT,
        ssim_weight=REFINEMENT_SSIM_WEIGHT,
        boundary_radius=BOUNDARY_RADIUS,
        region_dilation=REFINEMENT_REGION_DILATION,
        ssim_window_size=SSIM_WINDOW_SIZE,
        ssim_sigma=SSIM_SIGMA,
    ).to(device)
    encoder_parameters = list(model.encoder.parameters())
    decoder_parameters = [
        parameter for name, parameter in model.named_parameters()
        if not name.startswith("encoder.")
    ]
    optimizer = AdamW(
        [
            {
                "params": decoder_parameters,
                "lr": LEARNING_RATE, "name": "decoder",
                "weight_decay": DECODER_WEIGHT_DECAY
            },
            {
                "params": encoder_parameters,
                "lr": ENCODER_LEARNING_RATE,
                "name": "encoder",
                "weight_decay": ENCODER_WEIGHT_DECAY
            },
        ],
        betas=(0.9, 0.95),
    )
    start_epoch = 0
    global_step = 0
    best_evaluation_iou = float("-inf")
    if resume_checkpoint is not None:
        start_epoch = int(resume_checkpoint.get("epoch", -1)) + 1
        global_step = int(resume_checkpoint.get("global_step", 0))
        best_evaluation_iou = resumed_best_iou(
            resume_checkpoint, joint_settings.primary_tiles, model.refinement_tile_quota())
        optimizer_state = resume_checkpoint.get("optimizer")
        if not isinstance(optimizer_state, dict):
            raise ValueError("resume checkpoint does not contain optimizer state")
        optimizer.load_state_dict(optimizer_state)
    scheduler, lr_settings = create_scheduler(
        optimizer, DelayedCosine(EPOCHS, LR_DECAY_START_EPOCH, LR_MIN_FACTOR),
        start_epoch, resume_checkpoint,
    )
    active_stages = encoder_stages_for_epoch(start_epoch)
    model.encoder.set_trainable_stages(active_stages)
    report_model_diagnostics(model, optimizer, device)
    model = compile_training_model(model, COMPILE_MODEL)
    train_loader, evaluation_loader = make_loaders()
    checkpoint_dir = Path(CHECKPOINT_DIR)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_logger = create_run_logger(
        config, optimizer, start_epoch, routing_settings=routing_settings,
        joint_settings=joint_settings,
    )
    print(f"Utility supervision: {asdict(routing_settings)}; "
          f"resume epoch={start_epoch}, alpha={routing_settings.alpha(start_epoch):.3f}")
    print(f"Router gradient mode: {ROUTER_GRADIENT_MODE} (current training configuration)")

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, EPOCHS):
        requested_stages = encoder_stages_for_epoch(epoch)
        if requested_stages != active_stages:
            unwrapped_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            newly_trainable = tuple(
                stage + 1 for stage in requested_stages if stage not in active_stages
            )
            unwrapped_model.encoder.set_trainable_stages(requested_stages)
            model = compile_training_model(unwrapped_model, COMPILE_MODEL)
            active_stages = requested_stages
            print(f"epoch={epoch:03d} Encoder stages now trainable: {newly_trainable}")
        model.train()
        epoch_metric_sums: dict[str, float] = {}
        epoch_batches = 0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}",
            unit="batch",
            leave=True,
        )
        for batch_index, (image, mask) in enumerate(progress):
            image = image.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
                outputs = model(image, router_gradient_mode=ROUTER_GRADIENT_MODE,
                                **joint_settings.forward_kwargs())
                loss, metrics = compute_loss(
                    outputs, mask, config.output_tile_size,
                    final_prediction_loss, refinement_focused_loss,
                    epoch, routing_settings, joint_settings,
                )
                loss = loss / GRAD_ACCUM_STEPS

            loss.backward()
            for name, value in metrics.items():
                epoch_metric_sums[name] = epoch_metric_sums.get(name, 0.0) + value
            epoch_batches += 1
            should_step = (batch_index + 1) % GRAD_ACCUM_STEPS == 0
            if should_step:
                clip_model_gradients(
                    model._orig_mod if hasattr(model, "_orig_mod") else model,
                    GRAD_CLIP_NORM, GRAD_CLIP_MODE,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            progress.set_postfix(
                loss=f"{metrics['total']:.4f}",
                final_bce=f"{metrics['final_bce']:.4f}",
                final_iou=f"{metrics['final_iou']:.4f}",
                final_ssim=f"{metrics['final_ssim']:.4f}",
                local_bce=f"{metrics['localized_bce']:.4f}",
                local_ssim=f"{metrics['localized_ssim']:.4f}",
                final_loss=f"{metrics['final_loss']:.4f}",
                step=global_step,
            )

        evaluation = validate(
            model, evaluation_loader, device, final_prediction_loss, refinement_focused_loss,
            epoch, routing_settings, joint_settings,
        )
        epoch_metrics = {
            name: value / max(1, epoch_batches)
            for name, value in epoch_metric_sums.items()
        }
        finalize_routing_metrics(epoch_metrics)
        run_logger.log_epoch(
            epoch, global_step, epoch_metrics, evaluation,
            lr_metrics(optimizer, lr_settings, epoch),
        )
        print(
            f"epoch={epoch:03d} train_final_bce={epoch_metrics['final_bce']:.4f} "
            f"train_final_iou={epoch_metrics['final_iou']:.4f} "
            f"train_final_ssim={epoch_metrics['final_ssim']:.4f} "
            f"train_localized_bce={epoch_metrics['localized_bce']:.4f} "
            f"train_localized_ssim={epoch_metrics['localized_ssim']:.4f} "
            f"train_refinement_loss={epoch_metrics['refinement_loss']:.4f} "
            f"primary_tiles={epoch_metrics['primary_refinement_tiles']:.1f} "
            f"auxiliary_tiles={epoch_metrics['auxiliary_refinement_tiles']:.1f} "
            f"auxiliary_loss={epoch_metrics['auxiliary_refinement_loss']:.4f} "
            f"train_final_global_loss={epoch_metrics['final_global_loss']:.4f} "
            f"train_final_loss={epoch_metrics['final_loss']:.4f} "
            f"train_refinement_region_fraction={epoch_metrics['refinement_region_fraction']:.4f} "
            f"train_ssim_region_fraction={epoch_metrics['ssim_region_fraction']:.4f} "
            f"train_gate64_mean={epoch_metrics['gate64_mean']:.4f} "
            f"train_gate128_mean={epoch_metrics['gate128_mean']:.4f} "
            f"train_gate256_mean={epoch_metrics['gate256_mean']:.4f} "
            f"semantic_selected_tiles={epoch_metrics['semantic_selected_tiles']:.1f} "
            f"final_selected_tiles={epoch_metrics['final_selected_tiles']:.1f}"
        )
        print(
            f"Router alpha={epoch_metrics['routing_utility_alpha']:.3f} "
            f"boundary={epoch_metrics['routing_boundary_loss']:.4f} "
            f"utility={epoch_metrics['routing_utility_loss']:.4f} "
            f"boundary_weight={epoch_metrics['routing_boundary_weight']:.3f} "
            f"utility_weight={epoch_metrics['routing_utility_weight']:.3f} "
            f"boundary_contribution={epoch_metrics['routing_boundary_contribution']:.4f} "
            f"utility_contribution={epoch_metrics['routing_utility_contribution']:.4f} "
            f"sampled_rho={epoch_metrics['routing_sampled_spearman']:.4f} "
            f"exploration={epoch_metrics['routing_exploration_tiles']:.1f} "
            f"sampled_positive_capture="
            f"{epoch_metrics['routing_sampled_positive_utility_capture']:.4f}"
        )
        print(
            f"epoch={epoch:03d} eval_loss={evaluation['loss']:.4f} "
            f"eval_iou={evaluation['iou']:.4f} eval_dice={evaluation['dice']:.4f} "
            f"eval_gate64_mean={evaluation['gate64_mean']:.4f} "
            f"eval_gate128_mean={evaluation['gate128_mean']:.4f} "
            f"eval_gate256_mean={evaluation['gate256_mean']:.4f} "
            f"semantic_selected_tiles={evaluation['semantic_selected_tiles']:.1f} "
            f"final_selected_tiles={evaluation['final_selected_tiles']:.1f}"
        )
        print(
            "Train gate fractions below (0.75, 0.50, 0.25): "
            + "  ".join(
                f"{stage}=({epoch_metrics[f'gate{stage}_lt_0.75']:.4f}, "
                f"{epoch_metrics[f'gate{stage}_lt_0.50']:.4f}, "
                f"{epoch_metrics[f'gate{stage}_lt_0.25']:.4f})"
                for stage in ("64", "128", "256")
            )
        )
        print(
            "Eval gate fractions below (0.75, 0.50, 0.25): "
            + "  ".join(
                f"{stage}=({evaluation[f'gate{stage}_lt_0.75']:.4f}, "
                f"{evaluation[f'gate{stage}_lt_0.50']:.4f}, "
                f"{evaluation[f'gate{stage}_lt_0.25']:.4f})"
                for stage in ("64", "128", "256")
            )
        )
        print(
            f"IoU32: {evaluation['iou32']:.4f}  IoU64: {evaluation['iou64']:.4f}  "
            f"IoU128: {evaluation['iou128']:.4f}  IoU256: {evaluation['iou256']:.4f}  "
            f"IoUfinal: {evaluation['ioufinal']:.4f}\n"
            f"Recovery 32->64: {evaluation['recovery_32->64']:.4f}  "
            f"64->128: {evaluation['recovery_64->128']:.4f}  "
            f"128->256: {evaluation['recovery_128->256']:.4f}  "
            f"256->final: {evaluation['recovery_256->final']:.4f}"
        )

        scheduler.step()
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "lr_schedule": asdict(lr_settings),
            "epoch": epoch,
            "global_step": global_step,
            "config": config,
            "evaluation": evaluation,
            "routing_supervision": asdict(routing_settings),
            "router_gradient_mode": ROUTER_GRADIENT_MODE,
            "joint_refinement": asdict(joint_settings),
        }
        torch.save(checkpoint, checkpoint_dir / "latest.pt")
        if evaluation["iou"] > best_evaluation_iou:
            best_evaluation_iou = evaluation["iou"]
            torch.save(checkpoint, checkpoint_dir / "best.pt")
            print(f"epoch={epoch:03d} saved new best checkpoint")


if __name__ == "__main__":
    main()
