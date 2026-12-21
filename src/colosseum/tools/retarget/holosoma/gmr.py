# The IK solve is holosoma's ``gmr.py``, itself adapted from GMR (github.com/YanjieZe/GMR, MIT,
# Copyright 2025 Yanjieze); ``_CollisionLimit`` adapts ``mink.CollisionAvoidanceLimit`` of mink
# 1.1.0 (github.com/kevinzakka/mink, Apache-2.0, Kevin Zakka): the bound is in displacement units
# and the ground-root pairs are kept.
"""Per-frame IK of the calibrated source targets onto the T2 (GMR on mink)."""

from __future__ import annotations

import itertools

import mink
import mujoco
import numpy as np
from mink.limits.collision_avoidance_limit import (
  _is_pass_contype_conaffinity_check,
  _is_welded_together,
  compute_contact_normal_jacobian,
)
from mink.limits.limit import Constraint
from scipy.spatial.transform import Rotation

from colosseum.tools.retarget import robot_xml
from colosseum.tools.retarget.holosoma.config import GmrConfig
from colosseum.tools.retarget.holosoma.tables import tables

COLLISION_GROUP = 3
GROUND_GEOM = "floor"


def scene() -> mujoco.MjModel:
  """The T2 with a ground plane at z = 0."""
  spec = robot_xml.spec("t2")
  spec.worldbody.add_geom(name=GROUND_GEOM, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
  return spec.compile()


def robot_collision_geoms(model: mujoco.MjModel) -> list[int]:
  return [g for g in range(model.ngeom) if model.geom_group[g] == COLLISION_GROUP and model.geom_bodyid[g] != 0]


def ik_table(config: GmrConfig) -> dict[str, tuple[str, float, float, np.ndarray, np.ndarray]]:
  """T2 body -> (source joint, position weight, orientation weight, position offset, rotation
  offset wxyz), sorted by body name: the order of the IK tasks."""
  t = tables()
  table = {}
  for name, (body, position_weight, orientation_weight) in t.ik_map.items():
    if name in ("LeftFoot", "RightFoot"):
      orientation_scale = config.feet_orientation_scale
    elif name in ("Hips", "Chest"):
      orientation_scale = config.core_orientation_scale
    elif name in ("LeftForeArm", "LeftHand", "RightForeArm", "RightHand"):
      orientation_scale = config.hand_orientation_scale
    else:
      orientation_scale = 0.0
    position_scale = config.pelvis_position_scale if name == "Hips" else 1.0
    offset, (x, y, z, w) = t.joint_offsets[name]
    table[body] = (name, position_weight * position_scale, orientation_weight * orientation_scale,
                   np.asarray(offset), np.asarray((w, x, y, z)))
  return dict(sorted(table.items()))


class _CollisionLimit(mink.CollisionAvoidanceLimit):
  """mink's collision limit with its bound in the units of the QP variable (mink 1.1 returns it
  as a velocity, ``gain * (distance - margin) / dt``, which never binds), and the ground pairs on
  the floating root that mink drops as parent-child pairs added back."""

  def _construct_geom_id_pairs(self, geom_pairs):
    pairs = super()._construct_geom_id_pairs(geom_pairs)
    have = {tuple(sorted(pair)) for pair in pairs}
    for id_pair in self._collision_pairs_to_geom_id_pairs(geom_pairs):
      for geom_a, geom_b in itertools.product(*id_pair):
        body_a, body_b = int(self.model.geom_bodyid[geom_a]), int(self.model.geom_bodyid[geom_b])
        if body_a == body_b or (body_a != 0 and body_b != 0):
          continue
        key = tuple(sorted((int(geom_a), int(geom_b))))
        if key in have or _is_welded_together(self.model, geom_a, geom_b):
          continue
        if not _is_pass_contype_conaffinity_check(self.model, geom_a, geom_b):
          continue
        have.add(key)
        pairs.append((int(geom_a), int(geom_b)))
    return pairs

  def compute_qp_inequalities(self, configuration, dt):
    model, data = self.model, configuration.data
    upper_bound = np.full((self.max_num_contacts,), np.inf)
    coefficient_matrix = np.zeros((self.max_num_contacts, model.nv))
    distmax = self.collision_detection_distance
    min_dist = self.minimum_distance_from_collisions
    for idx, (geom1_id, geom2_id) in enumerate(self.geom_id_pairs):
      dist = mujoco.mj_geomDistance(model, data, geom1_id, geom2_id, distmax, self._fromto)
      if abs(dist - distmax) < 1e-12:
        continue
      row = compute_contact_normal_jacobian(model, data, geom1_id, geom2_id, self._fromto, self._normal, self._jac1, self._jac2)
      bound = self.gain * (dist - min_dist) if dist > min_dist else 0.0
      upper_bound[idx] = bound + self.bound_relaxation
      coefficient_matrix[idx] = (-1.0 if dist >= 0 else 1.0) * row
    return Constraint(G=coefficient_matrix, h=upper_bound)


class GmrRetargeter:
  """GMR's IK on the T2, with the collision limit and posture regularization of holosoma's corpus."""

  def __init__(self, config: GmrConfig) -> None:
    self.config = config
    self.model = scene()
    self.configuration = mink.Configuration(self.model)
    self.human_root_name = "Hips"
    self.scale_table = dict(tables().joint_scales)
    self.tasks = []
    self.task_by_joint = {}
    self.position_offsets = {}
    self.rotation_offsets = {}
    for body, (name, position_weight, orientation_weight, offset, rotation) in ik_table(config).items():
      if position_weight == 0 and orientation_weight == 0:
        continue
      task = mink.FrameTask(frame_name=body, frame_type="body", position_cost=position_weight,
                            orientation_cost=orientation_weight, lm_damping=1)
      self.task_by_joint[name] = task
      self.position_offsets[name] = offset
      self.rotation_offsets[name] = Rotation.from_quat(rotation, scalar_first=True)
      self.tasks.append(task)
    self.collision_limit = self._collision_limit()
    self.limits = [mink.ConfigurationLimit(self.model), self.collision_limit]

  def _collision_limit(self) -> _CollisionLimit:
    geoms = robot_collision_geoms(self.model)
    geom_pairs = [(geoms, geoms)]
    if self.config.ground_avoidance:
      geom_pairs.append((geoms, [self.model.geom(GROUND_GEOM).id]))
    return _CollisionLimit(self.model, geom_pairs=geom_pairs, gain=self.config.collision_gain,
                           minimum_distance_from_collisions=self.config.collision_min_distance_m,
                           collision_detection_distance=self.config.collision_detection_distance_m)

  def _scaled(self, frame):
    """Scale each target about the root in the world frame, then apply the effector offsets in the joint frame."""
    root_position, root_rotation = frame[self.human_root_name]
    scaled_root = self.scale_table[self.human_root_name] * root_position
    scaled = {self.human_root_name: [scaled_root, root_rotation]}
    for name, (position, rotation) in frame.items():
      if name in self.scale_table and name != self.human_root_name:
        scaled[name] = [(position - root_position) * self.scale_table[name] + scaled_root, rotation]
    result = {}
    for name, (position, rotation) in scaled.items():
      updated = Rotation.from_quat(rotation, scalar_first=True) * self.rotation_offsets[name]
      result[name] = [position + updated.apply(self.position_offsets[name]), updated.as_quat(scalar_first=True)]
    return result

  def _set_targets(self, frame) -> None:
    targets = self._scaled(frame)
    for name, task in self.task_by_joint.items():
      position, rotation = targets[name]
      task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rotation), position))

  def _error(self) -> float:
    return float(np.linalg.norm(np.concatenate([task.compute_error(self.configuration) for task in self.tasks])))

  def _step(self) -> None:
    dt = self.configuration.model.opt.timestep
    velocity = mink.solve_ik(self.configuration, self.tasks, dt, solver=self.config.solver,
                             damping=self.config.damping, limits=self.limits)
    self.configuration.integrate_inplace(velocity, dt)

  def solve(self, frame) -> np.ndarray:
    """One frame: a solve, then up to ``max_iterations`` more while the error falls by more than 1e-3."""
    self._set_targets(frame)
    current = self._error()
    self._step()
    following = self._error()
    iterations = 0
    while current - following > 0.001 and iterations < self.config.max_iterations:
      current = following
      self._step()
      following = self._error()
      iterations += 1
    return self.configuration.data.qpos.copy()

  def retarget(self, frames) -> np.ndarray:
    """``(T, nq)`` qpos (root position, root quaternion wxyz, joints) for the 50 Hz targets."""
    detection = self.collision_limit.collision_detection_distance
    self.collision_limit.collision_detection_distance = max(detection, self.config.initialization_detection_distance_m)
    try:
      for _ in range(self.config.initialization_steps):
        self.solve(frames[0])
    finally:
      self.collision_limit.collision_detection_distance = detection
    posture = None
    if self.config.posture_weight > 0.0:
      posture = mink.PostureTask(model=self.model, cost=self.config.posture_weight)
      self.tasks.append(posture)
    outputs = []
    for frame in frames:
      if posture is not None:
        posture.set_target(self.configuration.q.copy())
      outputs.append(self.solve(frame))
    qpos = np.stack(outputs)
    if not np.isfinite(qpos).all():
      raise ValueError("GMR produced non-finite qpos")
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    return qpos
