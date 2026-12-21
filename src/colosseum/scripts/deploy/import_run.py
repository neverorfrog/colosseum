#!/usr/bin/env python3
"""Import the latest checkpoint of a run from a remote machine and register it with its ONNX.

Usage:
  pixi run import-run --remote <host> --root <path to colosseum there> --run <run> --task t2-tracking

  # Named version (defaults to "latest"):
  pixi run import-run --remote <host> --root ... --run ... --task t2-tracking --name v2

  # Keep raw checkpoint in logs/:
  pixi run import-run ... --task t2-tracking --keep-checkpoint
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import tyro
import yaml
from loguru import logger
from pydantic.dataclasses import dataclass

from colosseum.scripts.deploy.export_policy import export_policy
from colosseum.utils.model_registry import MODELS_DIR, ModelRegistry


@dataclass(frozen=True)
class ImportRunConfig:
  remote: str = ""
  """Remote host (SSH alias or user@host)."""

  root: str = ""
  """Absolute path to colosseum root on the remote machine."""

  run: str = ""
  """Run name (directory under <root>/logs/<task>/)."""

  checkpoint: str = ""
  """Local checkpoint path (.pt). Set this to skip the remote fetch and export a locally-trained run.
  The run's config.yaml is expected at <checkpoint>/../../config.yaml."""

  task: str = ""
  """Task name for ONNX export (e.g. 't2-tracking'). Triggers the export."""

  name: str = "latest"
  """Registration name for the exported model (default: 'latest')."""

  log_dir: str = "./logs"
  """Local log directory (default: ./logs)."""

  keep_checkpoint: bool = False
  """Keep the raw .pt checkpoint in logs/ after export."""

  wandb: bool = False
  """Import wandb run data from the remote."""

  model_path: str | None = None
  """A deploy checkout's SPQR_MODEL_PATH: copies the model there (see export_policy)."""

  config_root: str | None = None
  """The checkout's SPQR_CONFIG_ROOT: with --slot, selects the model in its models.yaml."""

  slot: str | None = None
  """Body-policy slot to select (e.g. Locomotion)."""


def main() -> None:
  config = tyro.cli(ImportRunConfig)

  if config.checkpoint:
    ckpt_path = Path(config.checkpoint).resolve()
    if not ckpt_path.exists():
      logger.error(f"Checkpoint not found: {ckpt_path}")
      return
    # logs/<task>/<run>/checkpoints/<ckpt>.pt -> run dir two levels up
    local_run = ckpt_path.parent.parent
    run_name = config.run or local_run.name
    logger.success(f"Using local checkpoint '{ckpt_path.name}' (run '{run_name}')")
  else:
    ckpt_path, local_run, run_name = _fetch_remote(config)
    if ckpt_path is None:
      return

  if config.task:
    _export_onnx(config, local_run, ckpt_path)

    logger.success(f"Exported '{config.name}' for task '{config.task}'")

    # Only clean up the temp copy created by the remote fetch, never a local run dir.
    if not config.checkpoint and not config.keep_checkpoint:
      shutil.rmtree(local_run)
      logger.info(f"Cleaned up {local_run}")


def _fetch_remote(config: ImportRunConfig) -> tuple[Path | None, Path | None, str]:
  remote_root = Path(config.root)
  result = subprocess.run(
    ["ssh", config.remote, f"ls -d {remote_root / 'logs'}/*/{config.run} 2>/dev/null"],
    capture_output=True,
    text=True,
  )
  if result.returncode != 0 or not result.stdout.strip():
    logger.error(f"Run '{config.run}' not found under {config.remote}:{remote_root / 'logs'}/<task>/")
    return None, None, ""
  remote_run = Path(result.stdout.strip().split("\n")[0])
  remote_checkpoints = remote_run / "checkpoints"

  local_run = Path(config.log_dir) / remote_run.parent.name / config.run
  local_ckpt_dir = local_run / "checkpoints"
  local_ckpt_dir.mkdir(parents=True, exist_ok=True)

  # Find the latest checkpoint on the remote
  logger.info(f"Listing checkpoints on {config.remote}:{remote_checkpoints}")
  result = subprocess.run(
    # readlink: latest.pt is a symlink, and its ONNX is named after the target.
    ["ssh", config.remote, f"readlink -f $(ls -t {remote_checkpoints}/*.pt 2>/dev/null | head -1)"],
    capture_output=True,
    text=True,
  )
  if result.returncode != 0 or not result.stdout.strip():
    logger.error(f"No checkpoints found at {config.remote}:{remote_checkpoints}")
    return None, None, ""

  latest = result.stdout.strip().split("\n")[0]
  ckpt_name = Path(latest).name
  logger.info(f"Latest checkpoint: {ckpt_name}")

  ckpt_path = local_ckpt_dir / ckpt_name

  # Import checkpoint
  subprocess.run(
    ["scp", f"{config.remote}:{latest}", str(ckpt_path)],
    check=True,
  )

  # The ONNX the training process wrote next to it, the run's manifest and config: all required.
  for remote_file, local_file in (
    (Path(latest).with_suffix(".onnx"), ckpt_path.with_suffix(".onnx")),
    (remote_run / "manifest.yaml", local_run / "manifest.yaml"),
    (remote_run / "config.yaml", local_run / "config.yaml"),
  ):
    subprocess.run(["scp", f"{config.remote}:{remote_file}", str(local_file)], check=True)

  # Import diff.patch (uncommitted changes at train time, if any)
  subprocess.run(
    ["scp", f"{config.remote}:{remote_run / 'diff.patch'}", str(local_run / "diff.patch")],
    capture_output=True,
    text=True,
  )

  # Wandb import
  if config.wandb:
    _import_wandb(config, remote_root, remote_run, local_run)

  logger.success(f"Imported '{config.run}' from {config.remote}")
  return ckpt_path, local_run, config.run


def _import_wandb(config: ImportRunConfig, remote_root: Path, remote_run: Path, local_run: Path) -> None:
  wandb_id_path = local_run / "wandb_id.txt"
  subprocess.run(
    ["scp", f"{config.remote}:{remote_run / 'wandb_id.txt'}", str(wandb_id_path)],
    capture_output=True,
    text=True,
  )
  if not wandb_id_path.exists():
    logger.warning("No wandb_id.txt found on remote, skipping wandb import")
    return

  wandb_id = wandb_id_path.read_text().strip()
  logger.info(f"W&B run ID: {wandb_id}")

  remote_wandb_dir = remote_root / "logs" / "wandb"
  result = subprocess.run(
    ["ssh", config.remote, f"ls -d {remote_wandb_dir}/run-*-{wandb_id} 2>/dev/null"],
    capture_output=True,
    text=True,
  )
  if result.returncode == 0 and result.stdout.strip():
    remote_dir = result.stdout.strip().split("\n")[0]
    dir_name = Path(remote_dir).name
    local_wandb_dir = Path(config.log_dir) / "wandb"
    local_wandb_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Importing wandb run from {config.remote}:{remote_dir}")
    subprocess.run(
      ["scp", "-r", f"{config.remote}:{remote_dir}", str(local_wandb_dir / dir_name)],
      check=True,
    )
  else:
    logger.warning(f"No wandb run directory found for ID '{wandb_id}' on remote")


def _export_onnx(config: ImportRunConfig, run_dir: Path, ckpt_path: Path) -> None:
  # The run's own config, not the current task: the task may have changed or been removed since.
  saved = yaml.safe_load((run_dir / "config.yaml").read_text())
  if saved["task"]["name"] != config.task:
    raise ValueError(f"Run was trained for {saved['task']['name']!r}, not {config.task!r}")
  algo = saved["algo_cfg"]["name"].lower()
  task_name = config.task

  ckpt_path = ckpt_path.resolve()
  stem = ckpt_path.stem
  step_str = stem.split("_")[-1] if "_" in stem else stem
  try:
    step = int(step_str)
  except ValueError:
    step = -1

  rel_file = ModelRegistry.add_checkpoint(task_name, config.name, algo, ckpt_path, run_dir, step)
  _set_default_symlink(MODELS_DIR / task_name, rel_file)
  out_dir = MODELS_DIR / task_name / config.name

  remote_out = config.root and Path(config.root) / "models" / task_name / config.name
  if config.remote and remote_out:
    subprocess.run(
      ["ssh", config.remote, f"mkdir -p {remote_out}"],
      check=True,
    )
    subprocess.run(
      ["scp", "-r", f"{out_dir}/", f"{config.remote}:{remote_out.parent}/"],
      check=True,
    )
    logger.info(f"Uploaded to remote: {config.remote}:{remote_out}")

  if config.model_path:
    export_policy(
      task_name, config.name, Path(config.model_path).expanduser(),
      Path(config.config_root).expanduser() if config.config_root else None, config.slot,
    )


def _set_default_symlink(task_dir: Path, rel_file: str) -> None:
  link = task_dir / "default.onnx"
  if link.is_symlink() or link.exists():
    link.unlink()
  link.symlink_to(rel_file)


if __name__ == "__main__":
  main()
