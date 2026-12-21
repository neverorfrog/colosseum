"""Motion sets: named lists of mocap clips, independent of any task.

``tools/retarget/sets/<set>.yaml`` lists a set's clips (LAFAN/BONES-SEED BVH or Xsens MVNX
sources under ``data/``). The clips live in
``motions/<robot>/{retargeted,tracked}/<set>/<clip>.npz``:

  pixi run retarget --robot t2 --set bones                                  # -> retargeted/
  pixi run train task:t2-tracking --task.motion-set bones                   # a tracker
  pixi run record --checkpoint logs/t2-tracking/<run>/checkpoints/final.pt  # -> tracked/

A task selects its clips in a ``motions.yaml`` next to its config (``selection``): the
robot, a stage and a list of sets or ``set/clip`` entries, which must already be built.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from loguru import logger

from colosseum.utils import project_root, src_dir

if TYPE_CHECKING:
  import mujoco
  import numpy as np


@dataclass(frozen=True)
class Clip:
  name: str
  source: str
  start_s: float = 0.0
  end_s: float | None = None
  height_m: float | None = None
  filter_cutoff_hz: float = 0.0

  def __post_init__(self):
    def finite(value):
      return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    if not isinstance(self.name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", self.name):
      raise ValueError(f"Invalid clip name: {self.name!r}")
    if not finite(self.start_s) or self.start_s < 0:
      raise ValueError(f"{self.name}: start_s must be finite and nonnegative")
    if self.end_s is not None and (not finite(self.end_s) or self.end_s <= self.start_s):
      raise ValueError(f"{self.name}: end_s must be finite and greater than start_s")
    if self.height_m is not None and (not finite(self.height_m) or self.height_m <= 0):
      raise ValueError(f"{self.name}: height_m must be positive")
    if not finite(self.filter_cutoff_hz) or not 0 <= self.filter_cutoff_hz < 15:
      raise ValueError(f"{self.name}: filter_cutoff_hz must be in [0, 15)")
    if not isinstance(self.source, str):
      raise ValueError(f"{self.name}: source must be a path relative to data/")
    path = Path(self.source)
    if path.is_absolute() or ".." in path.parts:
      raise ValueError(f"{self.name}: source must be relative to data/")
    if not ((self.source.startswith(("lafan/", "bones-seed/")) and path.suffix == ".bvh")
            or (self.source.startswith("mvnx/") and path.suffix == ".mvnx")):
      raise ValueError(f"{self.name}: unsupported source {self.source!r}")


def fingerprint(*values, files=()) -> str:
  """Content hash of settings and files, independent of mtimes."""
  digest = hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode())
  for path in sorted(map(Path, files)):
    digest.update(str(path).encode())
    with path.open("rb") as stream:
      for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
  return digest.hexdigest()


def artifact_hash(path: Path) -> str:
  """Hash npz contents rather than ZIP timestamps."""
  import numpy as np
  digest = hashlib.sha256()
  with np.load(path, allow_pickle=False) as data:
    for key in sorted(data.files):
      array = data[key]
      digest.update(f"{key}:{array.dtype}:{array.shape}".encode())
      digest.update(array.tobytes())
  return digest.hexdigest()


SETS_DIR = src_dir() / "tools" / "retarget" / "sets"
STAGES = ("retargeted", "tracked")


@dataclass(frozen=True)
class MotionSet:
  name: str
  clips: tuple[Clip, ...]
  process: dict = field(default_factory=dict)
  """process_motions.ProcessConfig overrides, OmniRetarget only."""


def load(set_: str) -> MotionSet:
  """``sets/<set_>.yaml``: ``clips``, after ``include`` (other sets' clips), and ``process``."""
  path = SETS_DIR / f"{set_}.yaml"
  if not path.is_file():
    raise ValueError(f"Unknown motion set {set_!r}; available: {sorted(p.stem for p in SETS_DIR.glob('*.yaml'))}")
  entry = yaml.safe_load(path.read_text())
  unknown = set(entry) - {"include", "clips", "process"}
  if unknown:
    raise ValueError(f"{path}: unknown fields {sorted(unknown)}")
  included = tuple(c for name in entry.get("include", ()) for c in load(name).clips)
  try:
    clips = included + tuple(Clip(**c) for c in entry.get("clips", ()))
  except TypeError as error:
    raise ValueError(f"{path}: invalid clip fields: {error}") from error
  names = [c.name for c in clips]
  if not clips or len(names) != len(set(names)):
    raise ValueError(f"{path}: needs clips with unique names")
  if not isinstance(entry.get("process", {}), dict):
    raise ValueError(f"{path}: process settings must be a mapping")
  return MotionSet(set_, clips, entry.get("process", {}))


def select(selector: str) -> tuple[str, tuple[Clip, ...]]:
  """``set`` or ``set/clip`` -> (set name, the selected clips)."""
  set_, _, clip = selector.partition("/")
  clips = load(set_).clips
  if clip:
    clips = tuple(c for c in clips if c.name == clip)
    if not clips:
      raise ValueError(f"No clip {clip!r} in set {set_!r}")
  return set_, clips


def source(clip: Clip) -> Path:
  """The mocap file a clip is retargeted from."""
  return project_root() / "data" / clip.source


def motion_dir(robot: str, set_: str, stage: str = "retargeted") -> Path:
  if stage not in STAGES:
    raise ValueError(f"stage must be one of {STAGES}, not {stage!r}")
  return project_root() / "motions" / robot / stage / set_


def _files(robot: str, selector: str, stage: str) -> list[str]:
  set_, clips = select(selector)
  folder = motion_dir(robot, set_, stage)
  return [str(folder / f"{c.name}.npz") for c in clips]


def _build_hint(robot: str, stage: str) -> str:
  return ("`pixi run record --checkpoint <tracker>`" if stage == "tracked"
          else f"`pixi run retarget --robot {robot} --set <set>`")


def motion_files(robot: str, selector: str, stage: str = "retargeted") -> list[str]:
  """The clip files of ``selector`` (``set`` or ``set/clip``) in set order, never a folder
  scan. ``stage``: ``retargeted`` (kinematic references) or ``tracked`` (``pixi run
  record`` of a tracking policy in simulation). Missing clips only warn."""
  files = _files(robot, selector, stage)
  missing = [Path(f).stem for f in files if not Path(f).is_file()]
  if missing:
    logger.warning(f"{len(missing)} {stage} clips of {selector} missing for {robot}: {missing}; "
                   f"build them with {_build_hint(robot, stage)}")
  return files


def selection(path: str | Path) -> list[str]:
  """The clip files a ``motions.yaml`` selects, in its order: ``robot``, ``stage`` and
  ``motions``, a list of ``set`` or ``set/clip``. Raises if a selected clip is not built."""
  entry = yaml.safe_load(Path(path).read_text())
  if set(entry) != {"robot", "stage", "motions"}:
    raise ValueError(f"{path}: expected exactly 'robot', 'stage' and 'motions'")
  robot = entry["robot"]
  files = [f for selector in entry["motions"] for f in _files(robot, selector, entry["stage"])]
  if len(files) != len(set(files)):
    raise ValueError(f"{path}: a clip is selected twice")
  missing = [str(Path(f).relative_to(project_root())) for f in files if not Path(f).is_file()]
  if missing:
    raise FileNotFoundError(f"{path}: {len(missing)} selected clips are not built for {robot}: {missing}; "
                            f"build them with {_build_hint(robot, entry['stage'])}")
  return files


@functools.lru_cache
def contact_model(spec_fn: Callable, foot_geoms: tuple[tuple[str, ...], tuple[str, ...]]):
  import mujoco

  spec = spec_fn()
  spec.worldbody.add_geom(name="gait_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1])
  model = spec.compile()
  floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "gait_floor")
  feet = [[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in side] for side in foot_geoms]
  return model, mujoco.MjData(model), floor, feet


@functools.lru_cache(maxsize=None)
def clip_foot_contact(
  path: str,
  spec_fn: Callable,
  foot_geoms: tuple[tuple[str, ...], tuple[str, ...]],
  contact_dist: float = 0.006,
):
  """(T, 2) bool, left and right foot on the ground at every frame of a clip: the frame
  posed in MuJoCo (``spec_fn``'s model plus a floor), a foot down when one of its
  ``foot_geoms`` is within ``contact_dist`` of the floor. Cached per process."""
  import mujoco
  import numpy as np

  model, data, floor, feet = contact_model(spec_fn, foot_geoms)
  root = model.body(model.jnt_bodyid[0]).name
  clip = np.load(path, allow_pickle=True)
  assert [str(j) for j in clip["joint_names"]] == [model.joint(i).name for i in range(1, model.njnt)], (
    f"{path}: joint order"
  )
  r = [str(n) for n in clip["body_names"]].index(root)
  fromto = np.zeros(6)
  contact = np.zeros((len(clip["joint_pos"]), 2), dtype=bool)
  for t in range(len(contact)):
    data.qpos[:3], data.qpos[3:7] = clip["body_pos_w"][t, r], clip["body_quat_w"][t, r]
    data.qpos[7:] = clip["joint_pos"][t]
    mujoco.mj_forward(model, data)
    for i in range(2):
      contact[t, i] = min(mujoco.mj_geomDistance(model, data, floor, g, 0.5, fromto) for g in feet[i]) < contact_dist
  return contact


def root_ang_vel_local(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
  """Root angular velocity in the local body frame, central difference on SO(3)."""
  import numpy as np
  from scipy.spatial.transform import Rotation

  rots = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
  omega = np.empty((len(rots), 3))
  omega[1:-1] = (rots[:-2].inv() * rots[2:]).as_rotvec() / (2.0 * dt)
  omega[0] = (rots[0].inv() * rots[1]).as_rotvec() / dt
  omega[-1] = (rots[-2].inv() * rots[-1]).as_rotvec() / dt
  return omega


def save(model: mujoco.MjModel, joint_names: list[str], qpos: np.ndarray, fps: float, path: Path) -> None:
  """The clip format AMP and tracking read: finite-difference qvel, FK of every body,
  written to ``path``."""
  import mujoco
  import numpy as np
  dt = 1.0 / fps
  qvel = np.empty((len(qpos), model.nv))
  qvel[:, 0:3] = np.gradient(qpos[:, 0:3], dt, axis=0)
  qvel[:, 3:6] = root_ang_vel_local(qpos[:, 3:7], dt)
  qvel[:, 6:] = np.gradient(qpos[:, 7:], dt, axis=0)

  data = mujoco.MjData(model)
  n, nb = len(qpos), model.nbody - 1  # world excluded
  out = {k: np.empty((n, nb, d)) for k, d in (("body_pos_w", 3), ("body_quat_w", 4), ("body_lin_vel_w", 3), ("body_ang_vel_w", 3))}
  vel = np.zeros(6)
  for t in range(n):
    data.qpos[:] = qpos[t]
    data.qvel[:] = qvel[t]
    mujoco.mj_forward(model, data)
    out["body_pos_w"][t] = data.xpos[1:]
    out["body_quat_w"][t] = data.xquat[1:]
    for b in range(1, model.nbody):
      mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, b, vel, 0)
      out["body_ang_vel_w"][t, b - 1] = vel[0:3]
      out["body_lin_vel_w"][t, b - 1] = vel[3:6]
  out["root_pos_w"] = out["body_pos_w"][:, 0]
  out["root_quat_w"] = out["body_quat_w"][:, 0]
  out["root_lin_vel_w"] = out["body_lin_vel_w"][:, 0]
  out["root_ang_vel_w"] = out["body_ang_vel_w"][:, 0]
  out["body_names"] = np.array([mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, model.nbody)])
  out["fps"] = np.array([fps])
  out["joint_pos"] = qpos[:, 7:]
  out["joint_vel"] = qvel[:, 6:]
  out["joint_names"] = np.array(joint_names)
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(path, **out)

