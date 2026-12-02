"""Shared project and artifact locations for performance experiments."""

from pathlib import Path

PERF_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PERF_ROOT.parent
RESULTS_DIR: Path = PERF_ROOT / "runtime_results"
DEFAULT_CHECKPOINT: Path = PROJECT_ROOT / "checkpoints/best.pt"
