"""Common command-line options for evaluation entry points."""

from dataclasses import dataclass, field
from pathlib import Path

from colosseum.config.types.experiment import BaseExperimentConfig


@dataclass(frozen=True)
class BaseEvaluationConfig(BaseExperimentConfig):
  checkpoints: list[str] = field(default_factory=list)
  num_envs: int = 64
  seed: int = 0
  out: Path | None = None
  """Optional JSON result file."""
