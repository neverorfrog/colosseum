"""Admission gates of Holosoma-Tracker (arXiv 2611.40248, Table S7) on retargeted clips.

Adapted from holosoma_retargeting's ``cascaded_retargeting/qc.py`` (github.com/amazon-far/
holosoma, Apache-2.0), on the T2 geoms that collide in training: the ankle box is the
foot's ground contact, self-collision only between the pairs ``LIMB_SELF_COLLISION``
enables; the other non-foot geoms (MJCF group 3) are checked against the ground. Only the
gates the robot clip decides alone: the source-contact gates (floating feet and shins, the
hand-on-leg self-collision exemption) need the human source, which stored clips lack.
The gates read the stored values: the clip's qpos and velocities, at its own fps.

Usage:
    pixi run -e retarget python -m colosseum.tools.retarget.qc --set salsa
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import tyro

from colosseum.tools.retarget import robot_xml
from colosseum.utils import motions, project_root

COLLISION_GROUP = 3
FOOT_BODIES = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
FOOT_GEOMS = {"left": "left_ankle_collision", "right": "right_ankle_collision"}
# (geom name regex, contype, conaffinity) of robots/t2/collisions.py LIMB_SELF_COLLISION,
# mirrored because that module imports mjlab; every other geom is off in training.
_LEFT_ARM, _RIGHT_ARM, _LEFT_LEG, _RIGHT_LEG, _TORSO = 4, 8, 16, 32, 64
TRAINING_SELF_COLLISION = (
  (r"^left_(upperarm|forearm|wrist_pitch_link|wrist_roll_link)_collision$", _LEFT_ARM, _RIGHT_ARM),
  (r"^right_(upperarm|forearm|wrist_pitch_link|wrist_roll_link)_collision$", _RIGHT_ARM, _LEFT_ARM),
  (r"^left_(hip_pitch_link|thigh|knee|calf|ankle)_collision$", _LEFT_LEG, _LEFT_ARM | _RIGHT_ARM | _RIGHT_LEG),
  (r"^right_(hip_pitch_link|thigh|knee|calf|ankle)_collision$", _RIGHT_LEG, _LEFT_ARM | _RIGHT_ARM | _LEFT_LEG),
  (r"^(trunk|waist_box)_collision$", _TORSO, _LEFT_ARM | _RIGHT_ARM),
)


@dataclasses.dataclass(frozen=True)
class GateConfig:
  """Table S7 thresholds (holosoma's corpus preset)."""

  max_nonfoot_ground_depth_m: float = 0.005
  min_foot_ground_z_m: float = -0.005
  max_self_collision_depth_m: float = 0.030
  self_collision_report_depth_m: float = 0.010
  max_self_collision_report_fraction: float = 0.01
  """Self-collision deeper than ``self_collision_report_depth_m`` on at most this share of frames."""
  max_joint_limit_violation_rad: float = 1.0e-5
  max_root_linear_speed_m_s: float = 12.0
  max_root_angular_speed_rad_s: float = 20.0
  max_actuated_joint_speed_rad_s: float = 25.0
  max_root_linear_acceleration_m_s2: float = 120.0
  max_root_angular_acceleration_rad_s2: float = 250.0
  max_actuated_joint_acceleration_rad_s2: float = 500.0
  max_accel_sign_flip_fraction: float = 0.25
  """Share of (frame, joint) accelerations flipping sign against the previous frame: tremor."""
  accel_sign_flip_deadband_rad_s2: float = 1.0
  """Accelerations below this count as static, not as flips."""

  def kinematic_limits(self) -> dict[str, float]:
    return {
      "root_linear_speed_m_s": self.max_root_linear_speed_m_s,
      "root_angular_speed_rad_s": self.max_root_angular_speed_rad_s,
      "actuated_joint_speed_rad_s": self.max_actuated_joint_speed_rad_s,
      "root_linear_acceleration_m_s2": self.max_root_linear_acceleration_m_s2,
      "root_angular_acceleration_rad_s2": self.max_root_angular_acceleration_rad_s2,
      "actuated_joint_acceleration_rad_s2": self.max_actuated_joint_acceleration_rad_s2,
    }


class CollisionAuditor:
  """Per frame: ground penetration of the non-foot geoms, lowest point of each ankle box,
  and self-penetration depth between the pairs that collide in training (ground at z = 0)."""

  def __init__(self) -> None:
    self.model = robot_xml.spec("t2").compile()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.joint_names = robot_xml.joint_names("t2")
    self.geoms = [g for g in range(m.ngeom) if m.geom_group[g] == COLLISION_GROUP and m.geom_bodyid[g] != 0]
    self.labels = [f"{m.body(m.geom_bodyid[g]).name}:{m.geom(g).name or g}" for g in range(m.ngeom)]
    self.foot_geoms = {side: [m.geom(name).id] for side, name in FOOT_GEOMS.items()}
    feet = {m.body(body).id for body in FOOT_BODIES.values()}
    self.nonfoot_geoms = [g for g in self.geoms if m.geom_bodyid[g] not in feet]
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    for g in self.geoms:
      for pattern, contype, conaffinity in TRAINING_SELF_COLLISION:
        if re.match(pattern, m.geom(g).name):
          m.geom_contype[g], m.geom_conaffinity[g] = contype, conaffinity
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    self.joint_lower = m.jnt_range[hinges, 0]
    self.joint_upper = m.jnt_range[hinges, 1]

  def _lowest_z(self, geom: int) -> float:
    """Lowest point of a geom (bounding sphere for shapes without a closed form)."""
    m, d = self.model, self.data
    z = float(d.geom_xpos[geom][2])
    size = m.geom_size[geom]
    axis_z = d.geom_xmat[geom].reshape(3, 3)[2]
    kind = int(m.geom_type[geom])
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
      return z - float(size[0])
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
      return z - float(size[0]) - abs(float(axis_z[2])) * float(size[1])
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
      return z - float(np.abs(axis_z) @ size)
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
      radial = float(np.sqrt(max(0.0, 1.0 - float(axis_z[2]) ** 2)))
      return z - abs(float(axis_z[2])) * float(size[1]) - radial * float(size[0])
    return z - float(m.geom_rbound[geom])

  def audit(self, qpos: np.ndarray) -> dict[str, Any]:
    m, d = self.model, self.data
    frames = len(qpos)
    ground_depth = np.zeros(frames)
    ground_shape = [""] * frames
    self_depth = np.zeros(frames)
    self_shape = [""] * frames
    foot_z = {side: np.zeros(frames) for side in self.foot_geoms}
    for frame, values in enumerate(qpos):
      d.qpos[:] = values
      mujoco.mj_kinematics(m, d)
      for side, geoms in self.foot_geoms.items():
        foot_z[side][frame] = min(self._lowest_z(g) for g in geoms)
      for g in self.nonfoot_geoms:
        depth = -self._lowest_z(g)
        if depth > ground_depth[frame]:
          ground_depth[frame], ground_shape[frame] = depth, self.labels[g]
      mujoco.mj_collision(m, d)
      for c in d.contact[: d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if c.dist >= 0.0:
          continue
        if -c.dist > self_depth[frame]:
          self_depth[frame] = -float(c.dist)
          self_shape[frame] = "|".join(sorted((self.labels[g1], self.labels[g2])))

    def summary(depths, shapes):
      worst = int(np.argmax(depths))
      return {"max_depth_m": float(depths[worst]), "max_depth_frame": worst, "max_depth_shape": shapes[worst]}

    return {"ground": summary(ground_depth, ground_shape), "self": summary(self_depth, self_shape),
            "self_depths": self_depth, "foot_min_z_m": foot_z}


def training_body_pairs() -> list[tuple[str, str]]:
  """T2 body pairs with at least one geom pair that collides in training."""
  m = CollisionAuditor().model
  geoms = [g for g in range(m.ngeom) if m.geom_contype[g]]
  pairs = set()
  for i, a in enumerate(geoms):
    for b in geoms[i + 1:]:
      if m.geom_bodyid[a] != m.geom_bodyid[b] and (
        m.geom_contype[a] & m.geom_conaffinity[b] or m.geom_contype[b] & m.geom_conaffinity[a]
      ):
        pairs.add(tuple(sorted((m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name))))
  return sorted(pairs)


def backward_difference(values: np.ndarray, fps: float) -> np.ndarray:
  """``(v[t] - v[t-1]) * fps``; the first frame repeats the second."""
  result = np.zeros_like(values)
  if len(values) > 1:
    result[1:] = np.diff(values, axis=0) * fps
    result[0] = result[1]
  return result


def kinematic_metrics(velocity: np.ndarray, fps: float, deadband_rad_s2: float) -> dict[str, float]:
  """Peak speeds and accelerations (backward differences of the stored velocities, root
  linear 3 + angular 3 + joints) and the share of joint-acceleration sign flips."""
  acceleration = backward_difference(velocity, fps)
  joint_acceleration = acceleration[1:, 6:] if len(acceleration) > 1 else acceleration[:, 6:]
  flip_fraction = 0.0
  if len(joint_acceleration) > 1:
    sign = np.sign(joint_acceleration)
    active = np.abs(joint_acceleration) > deadband_rad_s2
    flip_fraction = float(np.mean((sign[1:] != sign[:-1]) & active[1:] & active[:-1]))
  return {
    "actuated_joint_accel_sign_flip_fraction": flip_fraction,
    "max_root_linear_speed_m_s": float(np.max(np.linalg.norm(velocity[:, :3], axis=1))),
    "max_root_angular_speed_rad_s": float(np.max(np.linalg.norm(velocity[:, 3:6], axis=1))),
    "max_actuated_joint_speed_rad_s": float(np.max(np.abs(velocity[:, 6:]))),
    "max_root_linear_acceleration_m_s2": float(np.max(np.linalg.norm(acceleration[:, :3], axis=1))),
    "max_root_angular_acceleration_rad_s2": float(np.max(np.linalg.norm(acceleration[:, 3:6], axis=1))),
    "max_actuated_joint_acceleration_rad_s2": float(np.max(np.abs(acceleration[:, 6:]))),
  }


def gate_reasons(gates: GateConfig, collision: dict, joint_violation: float, kinematics: dict) -> tuple[list[str], list[str]]:
  """(structural, quality) failure reasons; a clip passes when both are empty."""
  frames = len(collision["self_depths"])
  structural: list[str] = []
  quality: list[str] = []
  if joint_violation > gates.max_joint_limit_violation_rad:
    structural.append("joint_limit")
  if collision["ground"]["max_depth_m"] > gates.max_nonfoot_ground_depth_m + 1e-6:
    structural.append("nonfoot_ground_penetration")
  structural.extend(
    f"{side}_foot_ground_penetration"
    for side in ("left", "right")
    if float(np.min(collision["foot_min_z_m"][side])) < gates.min_foot_ground_z_m - 1e-6
  )
  if collision["self"]["max_depth_m"] > gates.max_self_collision_depth_m + 1e-6:
    structural.append("severe_self_collision_depth")
  persistent = np.count_nonzero(collision["self_depths"] > gates.self_collision_report_depth_m)
  if persistent / frames > gates.max_self_collision_report_fraction:
    structural.append("persistent_self_collision")
  for name, limit in gates.kinematic_limits().items():
    if kinematics[f"max_{name}"] > limit:
      quality.append(name)
  if kinematics["actuated_joint_accel_sign_flip_fraction"] > gates.max_accel_sign_flip_fraction:
    quality.append("actuated_joint_accel_oscillation")
  return structural, quality


def evaluate_clip(path: Path, auditor: CollisionAuditor, gates: GateConfig) -> dict[str, Any]:
  """The gate record of one stored clip (``motions.save`` format)."""
  data = np.load(path)
  order = [list(data["joint_names"]).index(name) for name in auditor.joint_names]
  joints = data["joint_pos"][:, order].astype(np.float64)
  # The root is body 0 (older clips have no root_* fields).
  qpos = np.concatenate([data["body_pos_w"][:, 0], data["body_quat_w"][:, 0], joints], axis=1).astype(np.float64)
  velocity = np.concatenate([data["body_lin_vel_w"][:, 0], data["body_ang_vel_w"][:, 0], data["joint_vel"][:, order]], axis=1)
  fps = float(np.asarray(data["fps"]).item())
  collision = auditor.audit(qpos)
  violation = float(np.max(np.maximum(0.0, np.maximum(auditor.joint_lower - joints, joints - auditor.joint_upper))))
  kinematics = kinematic_metrics(velocity.astype(np.float64), fps, gates.accel_sign_flip_deadband_rad_s2)
  structural, quality = gate_reasons(gates, collision, violation, kinematics)
  return {
    "clip": path.stem,
    "frames": len(qpos),
    "fps": fps,
    "pass": not structural and not quality,
    "structural_failure_reasons": structural,
    "quality_failure_reasons": quality,
    "ground": collision["ground"],
    "self": collision["self"],
    "self_frames_gt_report": int(np.count_nonzero(collision["self_depths"] > gates.self_collision_report_depth_m)),
    "foot_min_z_m": {side: float(z.min()) for side, z in collision["foot_min_z_m"].items()},
    "max_joint_limit_violation_rad": violation,
    "kinematics": kinematics,
  }


@dataclasses.dataclass
class QcConfig:
  set: str
  """A set, or ``set/clip``."""
  gates: GateConfig = dataclasses.field(default_factory=GateConfig)
  out: Path | None = None
  """Folder of the per-clip records; None: ``logs/qc/t2/<set>``."""


def main(cfg: QcConfig) -> list[dict[str, Any]]:
  clips = [Path(f) for f in motions.motion_files("t2", cfg.set)]
  out = cfg.out or project_root() / "logs/qc/t2" / cfg.set
  out.mkdir(parents=True, exist_ok=True)
  auditor = CollisionAuditor()
  records = []
  for path in clips:
    record = evaluate_clip(path, auditor, cfg.gates)
    (out / f"{path.stem}.json").write_text(json.dumps(record, indent=2))
    records.append(record)
  reasons = Counter(r for rec in records for r in rec["structural_failure_reasons"] + rec["quality_failure_reasons"])
  passed = sum(rec["pass"] for rec in records)
  print(f"{cfg.set}: {passed}/{len(records)} clips pass every gate; records in {out}")
  for reason, count in reasons.most_common():
    worst = [rec["clip"] for rec in records if reason in rec["structural_failure_reasons"] + rec["quality_failure_reasons"]]
    print(f"  {reason:40s} {count:4d}  e.g. {', '.join(worst[:3])}")
  return records


if __name__ == "__main__":
  main(tyro.cli(QcConfig))
