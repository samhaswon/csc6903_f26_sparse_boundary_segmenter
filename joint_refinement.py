"""Training-only tile budgets, independent of a checkpoint's inference budget."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class JointRefinementConfig:
    """Configure primary prediction tiles and detached auxiliary supervision."""

    primary_tiles: int = 128
    auxiliary_tiles: int = 128
    auxiliary_loss_weight: float = 0.1
    auxiliary_chunk_size: int = 32

    def __post_init__(self) -> None:
        if self.primary_tiles < 1 or self.auxiliary_tiles < 0:
            raise ValueError("require positive primary and nonnegative auxiliary counts")
        if self.auxiliary_chunk_size < 1:
            raise ValueError("auxiliary chunk size must be positive")
        if not math.isfinite(self.auxiliary_loss_weight) or self.auxiliary_loss_weight < 0:
            raise ValueError("auxiliary loss weight must be finite and nonnegative")

    @property
    def active_auxiliary_tiles(self) -> int:
        """Disable both auxiliary supervision and utility exploration for controls."""
        return self.auxiliary_tiles if self.auxiliary_loss_weight > 0 else 0

    def forward_kwargs(self) -> dict[str, int]:
        """Return training-only model arguments without changing inference config."""
        return {"primary_tiles": self.primary_tiles,
                "auxiliary_tiles": self.active_auxiliary_tiles,
                "auxiliary_chunk_size": self.auxiliary_chunk_size}
