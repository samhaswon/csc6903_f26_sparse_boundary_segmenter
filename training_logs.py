"""Timestamped training metrics and configuration snapshots."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping


class TrainingRunLogger:
    """Persist configuration and completed epoch metrics in a unique run folder."""

    def __init__(self, log_dir: str, hyperparameters: Mapping[str, object]) -> None:
        """Create a run folder and save its configuration.

        :param log_dir: Parent directory for training runs.
        :param hyperparameters: JSON-compatible configuration snapshot.
        """
        parent = Path(log_dir)
        parent.mkdir(parents=True, exist_ok=True)
        while True:
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%fZ")
            self.run_dir = parent / timestamp
            try:
                self.run_dir.mkdir()
                break
            except FileExistsError:
                continue
        with (self.run_dir / "hyperparameters.json").open("w", encoding="utf-8") as handle:
            json.dump(dict(hyperparameters), handle, indent=2, allow_nan=False)
            handle.write("\n")
        self.metrics_path = self.run_dir / "metrics.csv"
        self.fieldnames: list[str] | None = None

    def log_epoch(
        self,
        epoch: int,
        global_step: int,
        training: Mapping[str, float],
        evaluation: Mapping[str, float],
        learning_rates: Mapping[str, float],
    ) -> None:
        """Append metrics, closing the file after every completed epoch.

        :param epoch: Zero-based epoch, matching checkpoint metadata.
        :param global_step: Number of optimizer updates.
        :param training: Mean training metrics for the epoch.
        :param evaluation: Validation metrics for the epoch.
        :param learning_rates: Current learning rate for each optimizer group.
        """
        row: dict[str, int | float] = {"epoch": epoch, "global_step": global_step}
        row.update({f"train_{name}": value for name, value in training.items()})
        row.update({f"eval_{name}": value for name, value in evaluation.items()})
        row.update({f"lr_{name}": value for name, value in learning_rates.items()})
        first_row = self.fieldnames is None
        if first_row:
            self.fieldnames = list(row)
        if set(row) != set(self.fieldnames or []):
            raise ValueError("Training metric columns changed within the run")
        with self.metrics_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames or [])
            if first_row:
                writer.writeheader()
            writer.writerow(row)
