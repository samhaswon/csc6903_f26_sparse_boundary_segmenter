from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training_logs import TrainingRunLogger


class TrainingRunLoggerTests(unittest.TestCase):
    def test_recurrent_settings_support_logs_and_checkpoints(self) -> None:
        import torch

        import train_recurrent as recurrent
        from model import ModelConfig

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(recurrent, "LOG_DIR", directory):
                settings = recurrent.training_settings()
            self.assertNotIn("F", settings)
            self.assertEqual(settings["IMAGE_SIZE"], recurrent.IMAGE_SIZE)
            self.assertEqual(settings["RESUME_CHECKPOINT"], recurrent.RESUME_CHECKPOINT)
            optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
            logger = recurrent.base.create_run_logger(
                ModelConfig(), optimizer, 0, overrides=settings,
            )
            saved = json.loads((logger.run_dir / "hyperparameters.json").read_text())
            self.assertEqual(saved["training"]["IMAGE_SIZE"], recurrent.IMAGE_SIZE)
            self.assertNotIn("F", saved["training"])
            checkpoint_path = Path(directory) / "settings.pt"
            torch.save({"recurrent_settings": settings}, checkpoint_path)
            checkpoint = torch.load(checkpoint_path, weights_only=True)
            self.assertEqual(checkpoint["recurrent_settings"], settings)

    def test_separate_runs_and_persisted_epoch_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parameters = {"model": {"encoder_dims": (96, 192)}, "start_epoch": 5}
            logger = TrainingRunLogger(directory, parameters)
            other_run = TrainingRunLogger(directory, parameters)
            self.assertNotEqual(logger.run_dir, other_run.run_dir)
            self.assertRegex(logger.run_dir.name, r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d{6}Z$")
            saved = json.loads((logger.run_dir / "hyperparameters.json").read_text())
            self.assertEqual(saved["model"]["encoder_dims"], [96, 192])
            self.assertEqual(saved["start_epoch"], 5)
            for epoch in (5, 6):
                logger.log_epoch(
                    epoch, epoch * 10, {"total": 1.25, "gate64_lt_0.50": 0.2},
                    {"iou": 0.75, "recovery_32->64": 0.3}, {"encoder": 1e-5},
                )
            with logger.metrics_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["epoch"], "5")
            self.assertEqual(rows[1]["global_step"], "60")
            self.assertEqual(float(rows[0]["train_total"]), 1.25)
            self.assertEqual(float(rows[0]["eval_recovery_32->64"]), 0.3)
            self.assertEqual(float(rows[0]["lr_encoder"]), 1e-5)
            self.assertFalse((other_run.run_dir / "metrics.csv").exists())
            self.assertEqual(len(list(Path(directory).iterdir())), 2)

    def test_metric_schema_changes_fail_without_appending(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            logger = TrainingRunLogger(directory, {})
            logger.log_epoch(0, 1, {"total": 1.0}, {"iou": 0.5}, {})
            original = logger.metrics_path.read_text()
            with self.assertRaisesRegex(ValueError, "columns changed"):
                logger.log_epoch(1, 2, {"other": 2.0}, {"iou": 0.6}, {})
            self.assertEqual(logger.metrics_path.read_text(), original)


if __name__ == "__main__":
    unittest.main()
