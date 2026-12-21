"""IK tables of the cascaded retargeter, from our T2 SoMA registration.

``ik_map`` (source joint -> T2 body, position weight, orientation weight) is the registration's
``ik_match_table``; every joint scales by its ``human_scale_ratio`` and carries its
``human_joint_offsets`` (position in the joint frame, rotation xyzw), as soma-retargeter applies
them. Head is left out: the calibration has no anatomical Head frame (holosoma's G1 map has none).

The zero-pose frames (rotation from each anatomical frame to the joint frame of soma-retargeter's
zero pose) are computed once from ``external/soma-retargeter`` with its BVH importer:

    pixi run -e retarget python -m colosseum.tools.retarget.holosoma.tables
"""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path

import numpy as np

from colosseum.utils import project_root, src_dir

SOMA_DIR = src_dir() / "robots/t2/retarget/soma"
ZERO_POSE = Path(__file__).parent / "zero_pose_frames.json"


@dataclasses.dataclass(frozen=True)
class Tables:
  ik_map: dict[str, tuple[str, float, float]]
  joint_scales: dict[str, float]
  joint_offsets: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]]
  zero_pose_frame_offsets: dict[str, np.ndarray]

  @property
  def calibrated_joints(self) -> tuple[str, ...]:
    return tuple(self.ik_map)


@functools.cache
def tables() -> Tables:
  retargeter = json.loads((SOMA_DIR / "retargeter.json").read_text())
  scaler = json.loads((SOMA_DIR / "scaler.json").read_text())
  frames = {name: np.asarray(m) for name, m in json.loads(ZERO_POSE.read_text()).items()}
  ik_map = {}
  for name, entry in retargeter["ik_match_table"].items():
    if name not in frames:
      continue
    if entry["t_body"] != entry["r_body"]:
      raise ValueError(f"{name}: the IK map targets different bodies for position and orientation")
    ik_map[name] = (str(entry["t_body"]), float(entry["t_weight"]), float(entry["r_weight"]))
  if set(ik_map) != set(frames):
    raise ValueError(f"zero-pose frames {sorted(frames)} differ from the IK map {sorted(ik_map)}")
  ratio = float(scaler["human_scale_ratio"])
  offsets = {}
  for name in ik_map:
    position, rotation = scaler["human_joint_offsets"][name]
    offsets[name] = (tuple(map(float, position)), tuple(map(float, rotation)))
  return Tables(ik_map, {name: ratio for name in ik_map}, offsets, frames)


def compute_zero_pose_frames() -> dict[str, np.ndarray]:
  """Anatomical frame -> joint frame of soma-retargeter's zero pose, for the mapped joints."""
  from scipy.spatial.transform import Rotation
  from soma_retargeter.io.bvh import load_bvh

  from colosseum.tools.retarget.holosoma.source import anatomical_joint_frames

  path = project_root() / "external/soma-retargeter/soma_retargeter/assets/soma/soma_zero_frame0.bvh"
  skeleton, animation = load_bvh(str(path))
  world = np.asarray(animation.compute_global_transforms(0), dtype=np.float64)
  names = tuple(skeleton.joint_names)
  frames = anatomical_joint_frames(world[None, :, :3], names)
  retargeter = json.loads((SOMA_DIR / "retargeter.json").read_text())
  return {
    name: frames[name][0].T @ Rotation.from_quat(world[names.index(name), 3:]).as_matrix()
    for name in retargeter["ik_match_table"]
    if name in frames
  }


if __name__ == "__main__":
  result = compute_zero_pose_frames()
  ZERO_POSE.write_text(json.dumps({name: m.tolist() for name, m in result.items()}, indent=1))
  print(f"{len(result)} zero-pose frames -> {ZERO_POSE}")
