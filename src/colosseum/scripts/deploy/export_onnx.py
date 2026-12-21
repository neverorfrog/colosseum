#!/usr/bin/env python3
"""Export a colosseum checkpoint to ONNX. Every export is registered.

  pixi run python src/colosseum/scripts/deploy/export_onnx.py task:t1-velocity --name v1 --run-name t1-vel_ppo_20260101_120000
  pixi run python src/colosseum/scripts/deploy/export_onnx.py task:t1-velocity --name v1 --checkpoint path/to/model_1000.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

import tyro
import yaml
from loguru import logger
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

import colosseum.tasks  # noqa: F401 — populates the task registry
from colosseum.config.types.experiment import BaseExperimentConfig
from colosseum.scripts.deploy.export_policy import export_policy
from colosseum.utils.runs import resolve_checkpoint
from colosseum.utils.model_registry import MODELS_DIR, ModelRegistry


def _set_default_symlink(task_dir: Path, rel_file: str) -> None:
  """Point <task_dir>/default.onnx -> rel_file."""
  link = task_dir / "default.onnx"
  if link.is_symlink() or link.exists():
    link.unlink()
  link.symlink_to(rel_file)


@dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class ExportConfig(BaseExperimentConfig):
  """Export configuration."""

  checkpoint: str = "latest"
  """Checkpoint path or 'latest'."""

  run_name: str | None = None
  """Run name to export from (looks in ./logs/<run_name>/checkpoints/)."""

  name: str = ""
  """Registration name (e.g. 'v1'). Required."""

  model_path: str | None = None
  """A deploy checkout's SPQR_MODEL_PATH: copies the model there (see export_policy)."""

  config_root: str | None = None
  """The checkout's SPQR_CONFIG_ROOT: with --slot, selects the model in its models.yaml."""

  slot: str | None = None
  """Body-policy slot to select (e.g. Locomotion)."""


def main() -> None:
  """Export a trained policy checkpoint to ONNX."""
  config = tyro.cli(ExportConfig, config=(tyro.conf.CascadeSubcommandArgs,))

  ckpt = resolve_checkpoint(config.checkpoint, config.run_name)
  if ckpt is None or not ckpt.exists():
    display = f"run_name={config.run_name}" if config.run_name else f"checkpoint={config.checkpoint}"
    logger.error(f"No checkpoint found for {display}")
    sys.exit(1)

  task_name = config.task.name

  ckpt = ckpt.resolve()
  # The run's own config, not the current task: the task may have changed since.
  saved = yaml.safe_load((ckpt.parent.parent / "config.yaml").read_text())
  if saved["task"]["name"] != task_name:
    raise ValueError(f"Run was trained for {saved['task']['name']!r}, not {task_name!r}")
  algo = saved["algo_cfg"]["name"].lower()

  stem = ckpt.stem
  step_str = stem.split("_")[-1] if "_" in stem else stem
  try:
    step = int(step_str)
  except ValueError:
    step = -1

  if not config.name:
    logger.error("--name is required (e.g. --name v1)")
    sys.exit(1)

  rel_file = ModelRegistry.add_checkpoint(task_name, config.name, algo, ckpt, ckpt.parent.parent, step)
  _set_default_symlink(MODELS_DIR / task_name, rel_file)

  if config.model_path:
    export_policy(
      task_name, config.name, Path(config.model_path).expanduser(),
      Path(config.config_root).expanduser() if config.config_root else None, config.slot,
    )

  logger.success(f"Exported + registered '{config.name}': {rel_file}")


if __name__ == "__main__":
  main()
