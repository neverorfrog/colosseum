"""Training run lifecycle and artifacts: checkpoints, shutdown, and code pinning.

Checkpoint export copies the ONNX and manifest saved by training, without
rebuilding the policy. Stale checkpoint loads can retry against the run's saved
commit and diff in a cached source tree; COLOSSEUM_NO_PIN disables that retry.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from loguru import logger


def get_latest_checkpoint(
  checkpoint_dir: str | Path, pattern: str = "*.pt"
) -> Path | None:
  """Find the most recent checkpoint in a directory."""
  checkpoint_dir = Path(checkpoint_dir)

  if not checkpoint_dir.exists():
    return None

  checkpoints = list(checkpoint_dir.glob(pattern))

  if not checkpoints:
    return None

  latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
  return latest


def find_run_dir(run_name: str, log_dir: str | Path = "./logs") -> Path | None:
  """Runs live in ``<log_dir>/<task>/<run_name>``; the task folder is found by glob."""
  return next(Path(log_dir).glob(f"*/{run_name}"), None)


def resolve_checkpoint(
  checkpoint: str | None = None,
  run_name: str | None = None,
  log_dir: str | Path = "./logs",
) -> Path | None:
  """Resolve a checkpoint path.

  Priority:
    1. ``checkpoint`` — explicit file or directory (uses latest .pt if a dir).
    2. ``run_name``   — looks in ``<log_dir>/<task>/<run_name>/checkpoints/``.
    3. Auto-discover  — scans ``<log_dir>/`` for the most-recently modified
                        run directory that contains checkpoints.

  Returns ``None`` when nothing is found.
  """
  log_dir = Path(log_dir)

  if checkpoint and str(checkpoint).lower() != "latest":
    p = Path(checkpoint)
    if p.is_dir():
      return get_latest_checkpoint(p)
    return p if p.exists() else None

  run_dir = find_run_dir(run_name, log_dir) if run_name else None
  if run_dir is not None:
    ckpt = get_latest_checkpoint(run_dir / "checkpoints")
    if ckpt is not None:
      return ckpt

  if log_dir.exists():
    run_dirs = sorted(
      [d.parent for d in log_dir.glob("*/*/checkpoints")],
      key=lambda d: d.stat().st_mtime,
      reverse=True,
    )
    for run_dir in run_dirs:
      ckpt = get_latest_checkpoint(run_dir / "checkpoints")
      if ckpt is not None:
        return ckpt

  return None


def export_checkpoint(checkpoint_path: str | Path, output_path: str | Path) -> Path:
  """Copy a checkpoint's ONNX to ``output_path`` and its run's manifest beside it."""
  ckpt = Path(checkpoint_path).resolve()  # latest.pt -> model_X.pt
  onnx_file = ckpt.with_suffix(".onnx")
  manifest_file = ckpt.parent.parent / "manifest.yaml"
  for artifact in (onnx_file, manifest_file):
    if not artifact.is_file():
      raise FileNotFoundError(
        f"{artifact} not found: export requires training-time ONNX and manifest; retrain the run"
      )

  output_path = Path(output_path)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  shutil.copy2(onnx_file, output_path)
  shutil.copy2(manifest_file, output_path.with_suffix(".manifest.yaml"))
  logger.success(f"Copied {onnx_file.name} + run manifest to {output_path}")
  return output_path


def train_and_finalize(
  train: Callable[[], None], finalize: Callable[[str], None]
) -> None:
  """Save on Ctrl+C/SIGTERM; let finalization finish despite repeated signals."""
  finalizing = False

  def interrupt(signum, frame):
    nonlocal finalizing
    if not finalizing:
      finalizing = True
      raise KeyboardInterrupt

  previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
  try:
    for sig in previous:
      signal.signal(sig, interrupt)
    checkpoint = "final"
    try:
      train()
    except KeyboardInterrupt:
      checkpoint = "interrupted"
    finalizing = True
    finalize(checkpoint)
  finally:
    for sig, handler in previous.items():
      signal.signal(sig, handler)


PINNED_ENV = "COLOSSEUM_PINNED_RUN"
DISABLE_ENV = "COLOSSEUM_NO_PIN"
CACHE_ENV = "COLOSSEUM_CODE_CACHE"

# What load_state_dict says when the checkpoint and the current config disagree.
_STALE_MARKERS = ("size mismatch", "Missing key(s)", "Unexpected key(s)")

# Not in git, so an unpacked tree has none of them: the frozen walk checkpoints,
# the motion sets, and the runs themselves.
_DATA_DIRS = ("models", "motions", "data", "logs", "external")

# Written last, so a directory left behind by an interrupted unpack is rebuilt
# rather than imported from.
_STAMP = ".colosseum-code"


def _repo() -> Path:
  return Path(
    subprocess.run(
      [
        "git",
        "-C",
        str(Path(__file__).resolve().parent),
        "rev-parse",
        "--show-toplevel",
      ],
      capture_output=True,
      text=True,
      check=True,
    ).stdout.strip()
  )


def _flag(argv: list[str], name: str) -> str | None:
  for i, arg in enumerate(argv):
    if arg == name and i + 1 < len(argv):
      return argv[i + 1]
    if arg.startswith(f"{name}="):
      return arg.split("=", 1)[1]
  return None


def run_dir(argv: list[str], repo: Path) -> Path | None:
  """The run a command's arguments point at: <logs>/<task>/<run>/checkpoints/<ckpt>."""
  name = _flag(argv, "--run-name")
  if name:
    return find_run_dir(name, repo / "logs")
  checkpoint = _flag(argv, "--checkpoint")
  if not checkpoint:
    return None
  for parent in Path(checkpoint).resolve().parents:
    if parent.name == "checkpoints":
      return parent.parent
  return None


def pinned_code(repo: Path, run: Path) -> Path:
  """The run's code, unpacked once into the cache and reused after that."""
  commit = (run / "git_commit.txt").read_text().strip()
  diff = (run / "diff.patch").read_bytes()
  key = hashlib.sha256(commit.encode() + b"\0" + diff).hexdigest()[:16]

  cache = Path(os.environ.get(CACHE_ENV, Path.home() / ".cache" / "colosseum" / "code"))
  tree = cache / key
  if (tree / _STAMP).is_file():
    return tree

  shutil.rmtree(tree, ignore_errors=True)
  tree.mkdir(parents=True)
  with subprocess.Popen(
    ["git", "-C", str(repo), "archive", commit], stdout=subprocess.PIPE
  ) as git:
    subprocess.run(["tar", "-x", "-C", str(tree)], stdin=git.stdout, check=True)
  if git.returncode:
    raise RuntimeError(f"git archive {commit} failed")
  if diff.strip():
    subprocess.run(["git", "apply", str(run / "diff.patch")], cwd=tree, check=True)
  for name in _DATA_DIRS:
    source = repo / name
    # external/ is partly tracked (holosoma), so the archive already brought the
    # run's own copy of it: whatever the archive wrote stays.
    if source.exists() and not (tree / name).exists():
      (tree / name).symlink_to(source)

  (tree / _STAMP).write_text(f"{commit}\n{run.name}\n")
  logger.warning(f"Unpacked {commit[:7]} + {run.name}'s diff into {tree}")
  return tree


def reexec_if_stale(error: Exception, argv: list[str] | None = None) -> None:
  """Re-run this command against the checkpoint's own code, or return.

  Returns (leaving the caller to raise) when the error is not a stale-config
  one, when the run cannot be reconstructed, or when this process is already
  the pinned one.
  """
  if os.environ.get(PINNED_ENV) or os.environ.get(DISABLE_ENV):
    return
  if not any(marker in str(error) for marker in _STALE_MARKERS):
    return

  argv = list(sys.argv if argv is None else argv)
  repo = _repo()
  run = run_dir(argv[1:], repo)
  if run is None or not all(
    (run / f).is_file() for f in ("git_commit.txt", "diff.patch")
  ):
    return

  logger.warning(
    f"The checkpoint does not fit this working tree; retrying against the config {run.name} was trained with"
  )
  tree = pinned_code(repo, run)

  env = dict(os.environ, **{PINNED_ENV: run.name})
  existing = env.get("PYTHONPATH")
  env["PYTHONPATH"] = str(tree / "src") + (os.pathsep + existing if existing else "")

  spec = getattr(sys.modules["__main__"], "__spec__", None)
  command = (
    [sys.executable, "-m", spec.name, *argv[1:]] if spec else [sys.executable, *argv]
  )
  os.chdir(tree)
  os.execve(sys.executable, command, env)


__all__ = [
  "export_checkpoint",
  "get_latest_checkpoint",
  "find_run_dir",
  "resolve_checkpoint",
  "train_and_finalize",
  "pinned_code",
  "reexec_if_stale",
  "run_dir",
]
