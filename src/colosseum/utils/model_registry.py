"""Model registry for exported ONNX policies.

Managed file: models/registry.yaml

Every export is registered, and every training run exports itself when it ends. The
per-task "default" determines which model arena loads via models/<task>/default.onnx
symlink. A model's id is TASK/NAME (e.g. t2-tracking/nov8): frozen base skills
are given by id and resolved with ModelRegistry.checkpoint.

Directory layout:
  models/<task>/
    <name>/                    # per-model subfolder
      <task>_<algo>_<name>.onnx
      <task>_<algo>_<name>.pt
    default.onnx  -> <name>/<task>_<algo>_<name>.onnx
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from loguru import logger

from colosseum.utils import project_root
from colosseum.utils.runs import export_checkpoint

MODELS_DIR = project_root() / "models"
REGISTRY_PATH = MODELS_DIR / "registry.yaml"


def _load() -> dict:
  if REGISTRY_PATH.exists():
    return yaml.safe_load(REGISTRY_PATH.read_text()) or {}
  return {}


def _save(data: dict) -> None:
  REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
  REGISTRY_PATH.write_text(yaml.dump(data, default_flow_style=False, sort_keys=False))


class ModelRegistry:
  """Read/write the models/registry.yaml file.

  On-disk format:
      <task_name>:
        default: <name>
        models:
          <name>:
            file: <subdir/filename>   # relative to models/<task_name>/
            run: <run_directory>
            step: <global_step>
            created: <iso_timestamp>
  """

  @staticmethod
  def register(
    task: str,
    name: str,
    file: str,
    run: str,
    step: int,
  ) -> None:
    """Register a model. Sets as default if none exists yet."""
    data = _load()
    task_data = data.setdefault(task, {})
    models = task_data.setdefault("models", {})

    models[name] = {
      "file": file,
      "run": run,
      "step": step,
      "created": datetime.now(timezone.utc).isoformat(),
    }

    first = "default" not in task_data
    if first:
      task_data["default"] = name
      logger.info(f"Set default for '{task}' -> '{name}' (first registered)")

    _save(data)
    if first:
      _sync_default_symlink(task, name, models[name])
    logger.info(f"Registered '{name}' for task '{task}'")

  @staticmethod
  def add_checkpoint(task: str, name: str, algo: str, ckpt: Path, run_dir: Path, step: int) -> str:
    """Copy a checkpoint with its ONNX, manifest and run config/diff to models/<task>/<name>/
    and register it. Returns the ONNX path relative to models/<task>/."""
    out_dir = MODELS_DIR / task / name
    onnx = export_checkpoint(ckpt, out_dir / f"{task}_{algo.lower()}_{name}.onnx")
    shutil.copy2(Path(ckpt).resolve(), onnx.with_suffix(".pt"))
    for f in ("config.yaml", "diff.patch"):
      if (run_dir / f).exists():
        shutil.copy2(run_dir / f, out_dir / f)
    rel_file = f"{name}/{onnx.name}"
    ModelRegistry.register(task=task, name=name, file=rel_file, run=run_dir.name, step=max(step, 0))
    return rel_file

  @staticmethod
  def next_name(task: str) -> str:
    """The registry's date convention: nov11_1, nov11_2, ... (first one free, also on disk)."""
    now = datetime.now()
    prefix = f"{now:%b}".lower() + str(now.day)
    taken = set(_load().get(task, {}).get("models", {}))
    n = 1
    while f"{prefix}_{n}" in taken or (MODELS_DIR / task / f"{prefix}_{n}").exists():
      n += 1
    return f"{prefix}_{n}"

  @staticmethod
  def sync() -> list[str]:
    """Make registry.yaml list exactly the models on disk: drop entries whose ONNX is gone,
    register models/<task>/<name>/<task>_<algo>_<name>.onnx (with its .pt) it lacks."""
    changes = []
    for task, task_data in _load().items():
      for name, entry in task_data.get("models", {}).items():
        if not (MODELS_DIR / task / entry["file"]).is_file():
          ModelRegistry.remove(task, name)
          changes.append(f"- {task}/{name}")
    for onnx in sorted(MODELS_DIR.glob("*/*/*.onnx")):
      task, name = onnx.parts[-3], onnx.parts[-2]
      if not (onnx.name.startswith(f"{task}_") and onnx.stem.endswith(f"_{name}") and onnx.with_suffix(".pt").is_file()):
        continue
      if ModelRegistry.get(task, name) is None:
        import torch

        ckpt = torch.load(onnx.with_suffix(".pt"), map_location="cpu", weights_only=False)
        ModelRegistry.register(task, name, f"{name}/{onnx.name}", run="", step=int(ckpt.get("global_step", 0)))
        changes.append(f"+ {task}/{name}")
    return changes

  @staticmethod
  def checkpoint(model_id: str) -> Path:
    """TASK/NAME -> the registered model's .pt."""
    task, _, name = model_id.partition("/")
    entry = ModelRegistry.get(task, name)
    if entry is None:
      known = ", ".join(_load().get(task, {}).get("models", {})) or "none"
      raise KeyError(f"'{model_id}' is not in {REGISTRY_PATH} (ids are TASK/NAME; {task}: {known})")
    path = MODELS_DIR / task / Path(entry["file"]).with_suffix(".pt")
    if not path.is_file():
      raise FileNotFoundError(f"{path} is registered as '{model_id}' but missing")
    return path

  @staticmethod
  def get(task: str, name: str) -> dict | None:
    data = _load()
    return data.get(task, {}).get("models", {}).get(name)

  @staticmethod
  def get_default(task: str) -> dict | None:
    data = _load()
    task_data = data.get(task, {})
    default_name = task_data.get("default")
    if default_name:
      return task_data.get("models", {}).get(default_name)
    return None

  @staticmethod
  def set_default(task: str, name: str) -> None:
    data = _load()
    if task not in data:
      raise KeyError(f"Task '{task}' not in registry")
    if name not in data[task].get("models", {}):
      raise KeyError(f"Model '{name}' not found for task '{task}'")
    data[task]["default"] = name
    _save(data)
    _sync_default_symlink(task, name, data[task]["models"][name])

  @staticmethod
  def remove(task: str, name: str, delete_files: bool = False) -> None:
    data = _load()
    task_data = data.get(task)
    if not task_data:
      raise KeyError(f"Task '{task}' not in registry")
    if name not in task_data.get("models", {}):
      raise KeyError(f"Model '{name}' not found for task '{task}'")

    entry = task_data["models"].pop(name)

    if delete_files:
      _delete_model_subdir(task, entry.get("file", ""))

    if task_data.get("default") == name:
      remaining = list(task_data["models"])
      if remaining:
        task_data["default"] = remaining[0]
        logger.info(f"Default for '{task}' moved to '{remaining[0]}'")
        _sync_default_symlink(task, remaining[0], task_data["models"][remaining[0]])
      else:
        task_data.pop("default", None)
        _clear_default_symlink(task)
        if not task_data["models"]:
          del data[task]

    _save(data)
    logger.info(f"Removed '{name}' from task '{task}'")

  @staticmethod
  def list_models(task: str) -> list[dict]:
    data = _load()
    task_data = data.get(task, {})
    default_name = task_data.get("default")
    models = task_data.get("models", {})
    return [
      {"name": name, "default": (name == default_name), **info}
      for name, info in models.items()
    ]


# ------------------------------------------------------------------
# Symlink & file helpers
# ------------------------------------------------------------------

def _sync_default_symlink(task: str, name: str, entry: dict) -> None:
  task_dir = MODELS_DIR / task
  task_dir.mkdir(parents=True, exist_ok=True)
  link = task_dir / "default.onnx"
  _link_to(link, entry["file"])


def _clear_default_symlink(task: str) -> None:
  link = MODELS_DIR / task / "default.onnx"
  if link.is_symlink() or link.exists():
    link.unlink()


def _link_to(link: Path, target: str) -> None:
  if link.is_symlink() or link.exists():
    link.unlink()
  link.symlink_to(target)


def _delete_model_subdir(task: str, file_path: str) -> None:
  if not file_path:
    return
  task_dir = MODELS_DIR / task
  model_file = task_dir / file_path
  # Legacy registry entries can live directly in the task directory. Never
  # remove that directory, or follow a path outside this task's models.
  resolved_task = task_dir.resolve()
  if not model_file.resolve().is_relative_to(resolved_task):
    raise ValueError(f"Model path is outside {task_dir}: {file_path}")
  subdir = model_file.parent
  if subdir.resolve() == resolved_task:
    for suffix in (".onnx", ".pt", ".manifest.yaml"):
      model_file.with_suffix(suffix).unlink(missing_ok=True)
    return
  if subdir.exists() and subdir.is_dir():
    shutil.rmtree(subdir)
    logger.info(f"Deleted: {subdir}")
