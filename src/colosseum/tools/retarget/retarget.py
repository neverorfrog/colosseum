"""Retarget a motion set onto a robot: data/ -> motions/<robot>/retargeted/<set>.

The set (``--set``) is ``sets/<set>.yaml``, or one clip of it (``--set <set>/<clip>``).
The retargeter follows
from each clip's source:

  * BONES-SEED native SOMA BVHs -- NVIDIA's SOMA Retargeter (``booster_t2`` from our
    registration in ``robots/t2/retarget/soma``, the bundled ``booster_t1``); on the T2
    the OSQP ground correction (``t2_ground_contact``) then removes floor penetration,
    on the T1 ``process_motions.level_floor``. Otherwise no post-processing: the clip is
    only resampled to 50 Hz.
  * LAFAN, MVNX -- prepared to SMPL-X-ordered joint positions and solved by OmniRetarget
    (``retarget/omniretarget``, T2 only, 30 fps), then post-processed by
    ``process_motions`` with the set's ``process`` settings.

Each clip lands as a training-ready reference (``motions.save``) next to a json
with its provenance. Clips whose source and settings are unchanged are skipped. Runs in
the ``retarget`` pixi environment; the solvers run as subprocesses with their own logs.

Usage:
    pixi run retarget --robot t2 --set bones
    pixi run retarget --robot t2 --set bones/walk_ff_loop_180_R_001__A049
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
import tyro
from loguru import logger
from scipy.spatial.transform import Rotation

from colosseum.tools.retarget import prep_lafan, prep_mvnx
from colosseum.tools.retarget import process_motions as pm
from colosseum.tools.retarget import robot_xml
from colosseum.utils import motions, project_root

SOMA_ROOT = ["root_translateX", "root_translateY", "root_translateZ", "root_rotateX", "root_rotateY", "root_rotateZ"]


@dataclass
class RetargetConfig:
  robot: Literal["t1", "t2"]
  set: str
  """A set in ``sets/`` (e.g. ``bones``), or one clip of it (``bones/<clip>``)."""
  max_workers: int = 8
  """OmniRetarget clips solved in parallel."""
  self_collision_m: float | None = 0.005
  """OmniRetarget keeps the body pairs that collide in training this far apart (m); None: off."""
  output_set: str | None = None
  """Write to a separate set directory for comparison, e.g. bones-test."""
  soma_device: str = "cuda:0"
  """Warp device; cpu can run small SOMA experiments without CUDA."""
  clips: tuple[str, ...] = ()
  """Build only these clip names; empty selects the entire set."""


def python() -> list[str]:
  """This environment's interpreter, for the worker subprocesses."""
  return [sys.executable]


def run(command: list[str], log: Path, cwd: Path) -> None:
  """A worker subprocess with its output appended to ``log``, not the terminal: a terminal
  that stops reading (a dropped VS Code session) would otherwise freeze the build."""
  log.parent.mkdir(parents=True, exist_ok=True)
  with log.open("a") as stream:
    subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def soma(robot: str, source: Path, work: Path, log: Path, *, device: str = "cuda:0") -> tuple[np.ndarray, float]:
  """SOMA Retargeter (plus the T2 ground correction) on one native SOMA BVH: qpos, fps."""
  root, here = project_root(), Path(__file__).parent
  worker = [*python(), str(here / "soma_worker.py"), "--source", str(source)]
  worker += ["--device", device]
  target = (["--target", "booster_t2", "--registration", str(root / "src/colosseum/robots/t2/retarget/soma")]
            if robot == "t2" else ["--target", "booster_t1"])
  run([*worker, "--mode", "solve", "--output", str(work / "solve.csv"), *target], log, root)
  with (work / "solve.csv").open(newline="") as stream:
    values = np.array([[float(row[k]) for k in SOMA_ROOT + list(robot_xml.joint_names(robot))]
                       for row in csv.DictReader(stream)])
  qpos = np.column_stack((
    values[:, :3] / 100,
    Rotation.from_euler("xyz", values[:, 3:6], degrees=True).as_quat()[:, [3, 0, 1, 2]],
    np.deg2rad(values[:, 6:]),
  ))
  fps = 1.0 / float(re.search(r"^Frame Time:\s*(\S+)", source.read_text(), re.M).group(1))
  if abs(fps - round(fps)) / fps < 1e-4:
    fps = float(round(fps))
  if robot == "t2":
    run([*worker, "--mode", "contacts", "--output", str(work / "contacts.npz"), *target], log, root)
    np.savez(work / "raw.npz", qpos=qpos, fps=fps, weights=np.load(work / "contacts.npz")["weights"])
    run([*python(), str(here / "t2_ground_contact.py"), "--input", str(work / "raw.npz"),
         "--xml", str(robot_xml.XML["t2"]), "--output", str(work / "ground.npz")], log, root)
    qpos = np.load(work / "ground.npz")["qpos"]
  return qpos, fps


def omniretarget(robot: str, clips: list[motions.Clip], max_workers: int, self_collision_m: float | None, tmp: Path,
                 log: Path) -> dict[str, tuple[np.ndarray, float]]:
  """Batched OmniRetarget for LAFAN and MVNX clips: name -> (qpos, fps)."""
  if robot != "t2":
    raise ValueError("OmniRetarget is ported for the T2 only; T1 clips need a SOMA source")
  root = project_root()
  flat = tmp / "flat"
  flat.mkdir()
  for clip in clips:
    source = motions.source(clip)
    if clip.source.startswith("lafan/"):
      joints, height = prep_lafan.convert(source, clip)
    else:
      joints, height = prep_mvnx.convert(source, fps=30)
      joints = prep_lafan.prepare(joints, 30, clip)
      height = clip.height_m or height
    np.savez(flat / f"{clip.name}.npz", global_joint_positions=joints, height=height)
  run([*python(), "-m", "colosseum.tools.retarget.omniretarget.pipeline",
       "--task-type", "robot_only", "--data-format", "smplx", "--task-config.ground-range", "-10", "10",
       "--data-dir", str(flat), "--save-dir", str(tmp / "retargeted"),
       "--max-workers", str(max_workers),
       *([] if self_collision_m is None else ["--retargeter.self-collision.enable",
                                             "--retargeter.self-collision.tolerance", str(self_collision_m)])], log, root)
  nj = len(pm.ROBOTS[robot].joint_names)
  results = {}
  for clip in clips:
    result = tmp / "retargeted" / f"{clip.name}_original.npz"
    if result.is_file():
      with np.load(result) as data:
        qpos, fps = pm.load_raw(data, 30.0, nj)
      if len(qpos) >= 2 and np.isfinite(qpos).all():
        results[clip.name] = (qpos, fps)
  return results


def main(cfg: RetargetConfig) -> None:
  set_, clips = motions.select(cfg.set)
  motion_set = dataclasses.replace(motions.load(set_), clips=clips)
  if cfg.clips:
    unknown = set(cfg.clips) - {c.name for c in motion_set.clips}
    if unknown:
      raise ValueError(f"Unknown clip names: {sorted(unknown)}")
    motion_set = dataclasses.replace(motion_set, clips=tuple(c for c in motion_set.clips if c.name in cfg.clips))
  is_soma = {c.name: c.source.startswith("bones-seed/") for c in motion_set.clips}
  if any(c.source.startswith("bones-seed/") and (c.start_s or c.end_s is not None or c.height_m) for c in motion_set.clips):
    raise ValueError("BONES-SEED clips are retargeted whole: no start_s, end_s or height_m")
  bones = project_root() / "data/bones-seed"
  members = [c.source.removeprefix("bones-seed/") for c in motion_set.clips
             if c.source.startswith("bones-seed/") and not motions.source(c).is_file()]
  if members and (bones / "soma_uniform.tar.gz").is_file():
    logger.info(f"Extracting {len(members)} BONES-SEED takes from soma_uniform.tar.gz (one pass over the archive)")
    subprocess.run(["tar", "xzf", "soma_uniform.tar.gz", *members], cwd=bones, check=True)
  missing = [str(motions.source(c)) for c in motion_set.clips if not motions.source(c).is_file()]
  if missing:
    raise FileNotFoundError(f"Missing motion sources: {missing}")

  spec = pm.ROBOTS[cfg.robot]
  model = mujoco.MjModel.from_xml_path(str(spec.xml))
  process_cfg = pm.ProcessConfig(**({"clear_arms": cfg.robot == "t1"} | motion_set.process))
  if cfg.output_set is not None and not re.fullmatch(r"[a-zA-Z0-9_-]+", cfg.output_set):
    raise ValueError("output_set must contain only letters, numbers, underscores or hyphens")
  output_set = cfg.output_set or set_
  out = motions.motion_dir(cfg.robot, output_set)
  out.mkdir(parents=True, exist_ok=True)
  logs = project_root() / "logs/retarget" / cfg.robot / output_set

  def signature(clip: motions.Clip) -> str:
    # Code is left out on purpose: editing the repo must not redo clips.
    settings = "soma" if is_soma[clip.name] else dataclasses.asdict(process_cfg) | {"self_collision_m": cfg.self_collision_m}
    return motions.fingerprint(dataclasses.asdict(clip), cfg.robot, settings, files=[motions.source(clip)])

  todo = []
  for clip in motion_set.clips:
    output, meta = out / f"{clip.name}.npz", out / f"{clip.name}.json"
    previous = json.loads(meta.read_text()) if meta.exists() else {}
    if output.exists() and previous.get("clip_hash") == signature(clip) and previous.get("output") == motions.artifact_hash(output):
      logger.info(f"{clip.name}: up to date")
    else:
      todo.append(clip)

  failed = []

  def save(clip: motions.Clip, qpos: np.ndarray, fps: float) -> None:
    try:
      if is_soma[clip.name]:
        qpos = pm.resample(qpos, fps, process_cfg.output_fps)
        if cfg.robot == "t1":  # no T1 ground correction: SOMA sinks its feet up to 3 cm
          qpos = pm.level_floor(model, spec, qpos, process_cfg.output_fps)
      else:
        qpos, _ = pm.process(model, spec, qpos, fps, process_cfg)
    except ValueError as error:
      failed.append(f"{clip.name}: {error}")
      return
    output = out / f"{clip.name}.npz"
    motions.save(model, spec.joint_names, qpos, process_cfg.output_fps, output)
    (out / f"{clip.name}.json").write_text(json.dumps({
      "clip_hash": signature(clip), "output": motions.artifact_hash(output), "source": dataclasses.asdict(clip),
    }, indent=2))
    logger.info(f"{clip.name}: {len(qpos)} frames -> {output}")

  with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    native = [c for c in todo if is_soma[c.name]]
    for i, clip in enumerate(native):
      logger.info(f"{clip.name}: SOMA ({i + 1}/{len(native)})")
      (tmp / clip.name).mkdir()
      try:
        (logs / f"{clip.name}.log").unlink(missing_ok=True)
        save(clip, *soma(cfg.robot, motions.source(clip), tmp / clip.name, logs / f"{clip.name}.log",
                         device=cfg.soma_device))
      except subprocess.CalledProcessError:
        failed.append(f"{clip.name}: worker failed, see {logs / f'{clip.name}.log'}")
    rest = [c for c in todo if not is_soma[c.name]]
    if rest:
      (tmp / "omniretarget").mkdir()
      logger.info(f"OmniRetarget: {len(rest)} clips, log in {logs / 'omniretarget.log'}")
      results = omniretarget(cfg.robot, rest, cfg.max_workers, cfg.self_collision_m, tmp / "omniretarget",
                             logs / "omniretarget.log")
      for clip in rest:
        if clip.name in results:
          save(clip, *results[clip.name])
        else:
          failed.append(f"{clip.name}: OmniRetarget produced no valid qpos")
  if failed:
    raise RuntimeError("Retargeting failed for:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
  main(tyro.cli(RetargetConfig))
