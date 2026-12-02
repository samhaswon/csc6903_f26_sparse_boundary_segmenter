"""Epoch-indexed multiplicative learning-rate scheduling for DIS5K training."""

from dataclasses import dataclass
import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


@dataclass
class DelayedCosine:
    """Keep the initial rate through the decay boundary, then reach the floor."""

    epochs: int
    decay_start_epoch: int | None
    min_factor: float

    def __post_init__(self) -> None:
        if self.epochs < 1 or not 0.0 <= self.min_factor <= 1.0:
            raise ValueError("epochs must be positive and min_factor must be in [0, 1]")
        if self.decay_start_epoch is not None and not (
            0 <= self.decay_start_epoch < self.epochs - 1
        ):
            raise ValueError("decay_start_epoch must precede the final training epoch")

    def __call__(self, epoch: int) -> float:
        if self.decay_start_epoch is None or epoch <= self.decay_start_epoch:
            return 1.0
        progress = min(1.0, (epoch - self.decay_start_epoch)
                       / (self.epochs - 1 - self.decay_start_epoch))
        return self.min_factor + (1.0 - self.min_factor) * (1.0 + math.cos(
            math.pi * progress)) / 2.0


def create_scheduler(
    optimizer: Optimizer,
    settings: DelayedCosine,
    start_epoch: int = 0,
    checkpoint: dict | None = None,
) -> tuple[LambdaLR, DelayedCosine]:
    """Restore the next epoch's rate, including legacy constant-LR checkpoints.

    :param optimizer: Optimizer after its checkpoint state has been restored.
    :param settings: Schedule for fresh runs or checkpoints without schedule metadata.
    :param start_epoch: Next epoch to train.
    :param checkpoint: Optional checkpoint saved after an epoch-end scheduler step.
    """
    if checkpoint is not None and "lr_schedule" in checkpoint:
        settings = DelayedCosine(**checkpoint["lr_schedule"])
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    scheduler = LambdaLR(optimizer, settings, last_epoch=start_epoch - 1)
    if checkpoint is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scheduler.last_epoch != start_epoch:
            raise ValueError("scheduler and checkpoint epoch disagree")
    return scheduler, settings


def lr_metrics(optimizer: Optimizer, settings: DelayedCosine, epoch: int) -> dict[str, float]:
    """Return actual group rates and schedule metadata for the epoch being logged.

    :param optimizer: Current optimizer.
    :param settings: Effective schedule, restored from checkpoint when available.
    :param epoch: Epoch whose optimizer rates are being recorded.
    """
    return {**{group.get("name", str(index)): float(group["lr"])
               for index, group in enumerate(optimizer.param_groups)},
            "multiplier": settings(epoch),
            "decay_start_epoch": float(settings.decay_start_epoch
                                       if settings.decay_start_epoch is not None else -1),
            "min_factor": settings.min_factor}
