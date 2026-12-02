"""Distributed training entry point for Sparse Boundary Segmenter.

Run directly to use every visible GPU::

    python train_ddp.py

It may also be launched with torchrun::

    torchrun --standalone --nproc-per-node=2 train_ddp.py
"""

from __future__ import annotations

import os
from dataclasses import asdict, replace
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

import train as base
from data import PairedSegmentationDataset
from losses import FinalPredictionLoss, RefinementFocusedLoss
from model import ModelConfig, SparseBoundarySegmenter
from routing_supervision import finalize_routing_metrics


COMPILE_MODEL = False
USE_AMP = False
BATCH_SIZE = 1
MASTER_ADDR = "127.0.0.1"
MASTER_PORT = "29500"


def make_distributed_loaders(
    rank: int,
    world_size: int,
) -> tuple[DataLoader, DistributedSampler, DataLoader | None]:
    """Build a sharded training loader and a rank-zero evaluation loader.

    :param rank: Global distributed rank.
    :param world_size: Number of training processes.
    :return: Training loader, its sampler, and the optional evaluation loader.
    """
    training_dataset = PairedSegmentationDataset(
        base.IMAGE_DIR,
        base.MASK_DIR,
        base.IMAGE_SIZE,
        training=True,
    )
    train_sampler = DistributedSampler(
        training_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    )
    loader_args = {
        "batch_size": BATCH_SIZE,
        "num_workers": base.NUM_WORKERS,
        "pin_memory": True,
        "persistent_workers": base.NUM_WORKERS > 0,
    }
    train_loader = DataLoader(
        training_dataset,
        sampler=train_sampler,
        drop_last=True,
        **loader_args,
    )

    evaluation_loader = None
    if rank == 0:
        evaluation_dataset = PairedSegmentationDataset(
            base.EVAL_IMAGE_DIR,
            base.EVAL_MASK_DIR,
            base.IMAGE_SIZE,
            training=False,
        )
        evaluation_loader = DataLoader(
            evaluation_dataset,
            shuffle=False,
            drop_last=False,
            **loader_args,
        )
    return train_loader, train_sampler, evaluation_loader


def unwrap_compiled(module: torch.nn.Module) -> torch.nn.Module:
    """Return the module under an optional torch.compile wrapper.

    :param module: Possibly compiled module.
    :return: Uncompiled wrapped module.
    """
    return module._orig_mod if hasattr(module, "_orig_mod") else module


def wrap_for_training(model: SparseBoundarySegmenter, rank: int) -> torch.nn.Module:
    """Create a fresh DDP wrapper after a requires-grad schedule change.

    :param model: Unwrapped model owned by the process.
    :param rank: CUDA device and distributed rank.
    :return: DDP model, optionally compiled.
    """
    wrapped: torch.nn.Module = DDP(
        model,
        device_ids=[rank],
        output_device=rank,
        broadcast_buffers=True,
    )
    return base.compile_training_model(wrapped, COMPILE_MODEL)


def load_configuration() -> tuple[ModelConfig, dict[str, object] | None, Path | None]:
    """Load resume metadata or construct the default model configuration."""
    resume_path = Path(base.RESUME_CHECKPOINT) if base.RESUME_CHECKPOINT is not None else None
    if resume_path is not None and base.INITIALIZE_CHECKPOINT is not None:
        raise ValueError("choose either resume or weight-only initialization")
    if resume_path is None:
        config = ModelConfig(
            image_size=base.IMAGE_SIZE,
            pretrained_encoder=base.PRETRAINED_ENCODER,
            pretrained_weights_path=base.PRETRAINED_WEIGHTS_PATH,
            encoder_architecture=base.ENCODER_ARCHITECTURE,
            expanded_native_detail=base.EXPANDED_NATIVE_DETAIL,
            native_detail_channels=base.NATIVE_DETAIL_CHANNELS,
            p32_attention_dim=base.P32_ATTENTION_DIM,
            p256_cross_attention=base.P256_CROSS_ATTENTION,
            p128_mixing=base.P128_MIXING,
            p128_mixing_checkpoint=base.P128_MIXING_CHECKPOINT,
        )
        return config, None, None

    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"resume checkpoint {resume_path} is not a mapping")
    config = checkpoint.get("config")
    if not isinstance(config, ModelConfig):
        raise ValueError("resume checkpoint does not contain a ModelConfig")
    return config, checkpoint, resume_path


def clean_checkpoint_state(state: object) -> dict[str, torch.Tensor]:
    """Remove wrappers used by DDP and torch.compile from checkpoint keys."""
    if not isinstance(state, dict):
        raise ValueError("resume checkpoint does not contain a model state dictionary")
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            continue
        while key.startswith("module.") or key.startswith("_orig_mod."):
            key = key.removeprefix("module.").removeprefix("_orig_mod.")
        if key.startswith("detail_proposal."):
            continue
        cleaned[key] = value
    return cleaned


def create_losses(device: torch.device) -> tuple[FinalPredictionLoss, RefinementFocusedLoss]:
    """Construct the same loss modules used by single-process training."""
    final_loss = FinalPredictionLoss(
        bce_weight=base.FINAL_BCE_WEIGHT,
        iou_weight=base.FINAL_IOU_WEIGHT,
        ssim_weight=base.FINAL_SSIM_WEIGHT,
        iou_smooth=base.IOU_SMOOTH,
        ssim_window_size=base.SSIM_WINDOW_SIZE,
        ssim_sigma=base.SSIM_SIGMA,
    ).to(device)
    refinement_loss = RefinementFocusedLoss(
        bce_weight=base.REFINEMENT_BCE_WEIGHT,
        ssim_weight=base.REFINEMENT_SSIM_WEIGHT,
        boundary_radius=base.BOUNDARY_RADIUS,
        region_dilation=base.REFINEMENT_REGION_DILATION,
        ssim_window_size=base.SSIM_WINDOW_SIZE,
        ssim_sigma=base.SSIM_SIGMA,
    ).to(device)
    return final_loss, refinement_loss


def distributed_worker(rank: int, world_size: int) -> None:
    """Train on one GPU and coordinate evaluation/checkpointing on rank zero."""
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        if USE_AMP or COMPILE_MODEL:
            base.configure_cuda()
        torch.manual_seed(base.SEED + rank)
        device = torch.device("cuda", rank)
        config, resume_checkpoint, resume_path = load_configuration()
        joint_settings = base.joint_refinement_config(resume_checkpoint)
        routing_settings = replace(base.routing_config(resume_checkpoint),
                                   exploration_tiles=joint_settings.active_auxiliary_tiles)

        if base.INITIALIZE_CHECKPOINT is not None:
            model = base.load_detail_initialization(
                Path(base.INITIALIZE_CHECKPOINT), expanded=base.EXPANDED_NATIVE_DETAIL,
                internal_channels=base.NATIVE_DETAIL_CHANNELS,
                p128_mixing=base.P128_MIXING,
                p128_checkpoint=base.P128_MIXING_CHECKPOINT,
                p256_cross_attention=base.P256_CROSS_ATTENTION,
                p32_attention_dim=base.P32_ATTENTION_DIM).to(device)
        else:
            model = SparseBoundarySegmenter(
                config,
                load_pretrained_encoder=resume_checkpoint is None and rank == 0,
            ).to(device)
        config = model.config
        if resume_checkpoint is not None:
            model.load_state_dict(
                clean_checkpoint_state(resume_checkpoint.get("model")),
                strict=True,
            )
            if rank == 0:
                print(f"Resuming full model from {resume_path}; pretrained file was not reloaded")
        model.encoder.set_trainable_stages(())

        encoder_parameters = list(model.encoder.parameters())
        decoder_parameters = [
            parameter for name, parameter in model.named_parameters()
            if not name.startswith("encoder.")
        ]
        optimizer = AdamW(
            [
                {
                    "params": decoder_parameters,
                    "lr": base.LEARNING_RATE,
                    "name": "decoder",
                    "weight_decay": base.DECODER_WEIGHT_DECAY
                },
                {
                    "params": encoder_parameters,
                    "lr": base.ENCODER_LEARNING_RATE,
                    "name": "encoder",
                    "weight_decay": base.ENCODER_WEIGHT_DECAY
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
            best_evaluation_iou = base.resumed_best_iou(
                resume_checkpoint, joint_settings.primary_tiles, model.refinement_tile_quota())
            optimizer_state = resume_checkpoint.get("optimizer")
            if not isinstance(optimizer_state, dict):
                raise ValueError("resume checkpoint does not contain optimizer state")
            optimizer.load_state_dict(optimizer_state)

        scheduler, lr_settings = base.create_scheduler(
            optimizer, base.DelayedCosine(
                base.EPOCHS, base.LR_DECAY_START_EPOCH, base.LR_MIN_FACTOR),
            start_epoch, resume_checkpoint,
        )
        active_stages = base.encoder_stages_for_epoch(start_epoch)
        model.encoder.set_trainable_stages(active_stages)
        training_model = wrap_for_training(model, rank)
        if rank == 0:
            print(
                f"DDP training on {world_size} GPUs; evaluation uses cuda:0; "
                f"compile={COMPILE_MODEL} amp={USE_AMP}"
            )
            base.report_model_diagnostics(model, optimizer, device)

        final_loss, refinement_loss = create_losses(device)
        train_loader, train_sampler, evaluation_loader = make_distributed_loaders(
            rank,
            world_size,
        )
        checkpoint_dir = Path(base.CHECKPOINT_DIR)
        run_logger = None
        if rank == 0:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            run_logger = base.create_run_logger(
                config, optimizer, start_epoch, world_size,
                {"BATCH_SIZE": BATCH_SIZE, "COMPILE_MODEL": COMPILE_MODEL, "USE_AMP": USE_AMP},
                routing_settings=routing_settings,
                joint_settings=joint_settings,
            )
            print(f"Router gradient mode: {base.ROUTER_GRADIENT_MODE} "
                  "(current training configuration)")
        dist.barrier()

        optimizer.zero_grad(set_to_none=True)
        for epoch in range(start_epoch, base.EPOCHS):
            requested_stages = base.encoder_stages_for_epoch(epoch)
            if requested_stages != active_stages:
                dist.barrier()
                del training_model
                model.encoder.set_trainable_stages(requested_stages)
                newly_trainable = tuple(
                    stage + 1 for stage in requested_stages if stage not in active_stages
                )
                active_stages = requested_stages
                training_model = wrap_for_training(model, rank)
                if rank == 0:
                    print(f"epoch={epoch:03d} Encoder stages now trainable: {newly_trainable}")

            train_sampler.set_epoch(epoch)
            training_model.train()
            epoch_metric_sums: dict[str, float] = {}
            epoch_batches = 0
            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{base.EPOCHS}",
                unit="batch",
                leave=True,
                disable=rank != 0,
            )
            for batch_index, (image, mask) in enumerate(progress):
                image = image.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                should_step = (
                    (batch_index + 1) % base.GRAD_ACCUM_STEPS == 0
                    or batch_index + 1 == len(train_loader)
                )
                ddp_model = unwrap_compiled(training_model)
                if not isinstance(ddp_model, DDP):
                    raise TypeError("training model does not contain a DDP wrapper")
                sync_context = nullcontext() if should_step else ddp_model.no_sync()
                with sync_context:
                    with torch.autocast(
                        "cuda",
                        dtype=torch.bfloat16,
                        enabled=USE_AMP,
                    ):
                        outputs = training_model(
                            image, router_gradient_mode=base.ROUTER_GRADIENT_MODE,
                            **joint_settings.forward_kwargs())
                        loss, metrics = base.compute_loss(
                            outputs,
                            mask,
                            config.output_tile_size,
                            final_loss,
                            refinement_loss,
                            epoch,
                            routing_settings,
                            joint_settings,
                        )
                        scaled_loss = loss / base.GRAD_ACCUM_STEPS
                    scaled_loss.backward()

                for name, value in metrics.items():
                    epoch_metric_sums[name] = epoch_metric_sums.get(name, 0.0) + value
                epoch_batches += 1
                if should_step:
                    base.clip_model_gradients(
                        ddp_model.module, base.GRAD_CLIP_NORM, base.GRAD_CLIP_MODE,
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                if rank == 0:
                    progress.set_postfix(loss=f"{metrics['total']:.4f}", step=global_step)

            metric_names = sorted(epoch_metric_sums)
            metric_totals = torch.tensor(
                [epoch_metric_sums[name] for name in metric_names] + [float(epoch_batches)],
                dtype=torch.float64,
                device=device,
            )
            dist.reduce(metric_totals, dst=0, op=dist.ReduceOp.SUM)
            dist.barrier()
            evaluation: dict[str, float] | None = None
            if rank == 0:
                if evaluation_loader is None:
                    raise RuntimeError("rank zero evaluation loader was not created")
                evaluation = base.validate(
                    model,
                    evaluation_loader,
                    device,
                    final_loss,
                    refinement_loss,
                    epoch,
                    routing_settings,
                    joint_settings,
                )
                if run_logger is None:
                    raise RuntimeError("rank zero run logger was not created")
                reduced_metrics = metric_totals.tolist()
                epoch_metrics = {
                    name: value / max(1.0, reduced_metrics[-1])
                    for name, value in zip(metric_names, reduced_metrics[:-1], strict=True)
                }
                finalize_routing_metrics(epoch_metrics)
                run_logger.log_epoch(
                    epoch, global_step, epoch_metrics, evaluation,
                    base.lr_metrics(optimizer, lr_settings, epoch),
                )
                print(
                    f"epoch={epoch:03d} eval_loss={evaluation['loss']:.4f} "
                    f"eval_iou={evaluation['iou']:.4f} "
                    f"eval_dice={evaluation['dice']:.4f} "
                    f"primary_tiles={epoch_metrics['primary_refinement_tiles']:.1f} "
                    f"auxiliary_tiles={epoch_metrics['auxiliary_refinement_tiles']:.1f} "
                    f"auxiliary_loss={epoch_metrics['auxiliary_refinement_loss']:.4f} "
                    f"semantic_selected_tiles={evaluation['semantic_selected_tiles']:.1f} "
                    f"final_selected_tiles={evaluation['final_selected_tiles']:.1f}"
                )
                print(
                    f"Router alpha={epoch_metrics['routing_utility_alpha']:.3f} "
                    f"boundary={epoch_metrics['routing_boundary_loss']:.4f} "
                    f"utility={epoch_metrics['routing_utility_loss']:.4f} "
                    f"boundary_weight={epoch_metrics['routing_boundary_weight']:.3f} "
                    f"utility_weight={epoch_metrics['routing_utility_weight']:.3f} "
                    f"boundary_contribution="
                    f"{epoch_metrics['routing_boundary_contribution']:.4f} "
                    f"utility_contribution={epoch_metrics['routing_utility_contribution']:.4f} "
                    f"sampled_rho={epoch_metrics['routing_sampled_spearman']:.4f} "
                    f"exploration={epoch_metrics['routing_exploration_tiles']:.1f}"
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
                    "router_gradient_mode": base.ROUTER_GRADIENT_MODE,
                    "joint_refinement": asdict(joint_settings),
                }
                torch.save(checkpoint, checkpoint_dir / "latest.pt")
                if evaluation["iou"] > best_evaluation_iou:
                    best_evaluation_iou = evaluation["iou"]
                    torch.save(checkpoint, checkpoint_dir / "best.pt")
                    print(f"epoch={epoch:03d} saved new best checkpoint")
            if rank != 0:
                scheduler.step()
            dist.barrier()
    finally:
        dist.destroy_process_group()


def main() -> None:
    """Use torchrun's environment or spawn one process per visible GPU."""
    gpu_count = torch.cuda.device_count()
    if gpu_count < 2:
        raise RuntimeError(f"DDP training requires at least two visible GPUs, found {gpu_count}")

    world_size_env = os.environ.get("WORLD_SIZE")
    if world_size_env is not None:
        world_size = int(world_size_env)
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if world_size != gpu_count:
            raise RuntimeError(
                f"torchrun world size {world_size} must use all {gpu_count} visible GPUs"
            )
        if rank != local_rank:
            raise RuntimeError("multi-node training is not supported by this entry point")
        distributed_worker(local_rank, world_size)
        return

    os.environ.setdefault("MASTER_ADDR", MASTER_ADDR)
    os.environ.setdefault("MASTER_PORT", MASTER_PORT)
    mp.spawn(distributed_worker, args=(gpu_count,), nprocs=gpu_count, join=True)


if __name__ == "__main__":
    main()
