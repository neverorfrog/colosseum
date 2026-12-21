"""Layer 1: Universal reward functions (robot-agnostic).

These training wrapper functions work across all robots and tasks.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers import ManagerTermBase
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
)
from mjlab.utils.lab_api.string import resolve_matching_names_values


if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


class pose_deviation_penalty:
  """Penalize joint deviation from default pose with per-joint weights.

  Supports three velocity regimes (standing/walking/running) with separate
  weight dicts, mirroring variable_posture's API but using a weighted sum
  instead of mean-exp so each joint's signal is never diluted by others.

  Weighted sum: sum(w_i * (q_i - q_default_i)²). Use negative term weight.
  The regime split reads linear command speed only unless ``include_yaw=True``
  adds |cmd_yaw| in too (off by default to keep existing callers unchanged).

  ``use_actual_velocity=True`` (off by default) reads the command term's
  EMA-filtered velocity instead of the raw command for the regime split. The
  raw command can be zeroed instantly (e.g. a stop-cycle event), but the robot's
  real velocity decays only through the filter -- gating on the raw command
  then snaps the standing weights on while the robot still has real momentum,
  fighting the balance recovery it needs at that exact moment (observed as
  oscillation and too-close feet right after high-speed stops).
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    def _resolve(key: str) -> torch.Tensor:
      _, _, weights = resolve_matching_names_values(
        data=cfg.params[key],
        list_of_strings=joint_names,
      )
      return torch.tensor(weights, device=env.device, dtype=torch.float32)

    self.weights_standing = _resolve("weights_standing")
    self.weights_walking = (
      _resolve("weights_walking")
      if "weights_walking" in cfg.params
      else self.weights_standing
    )
    self.weights_running = (
      _resolve("weights_running")
      if "weights_running" in cfg.params
      else self.weights_walking
    )
    # Standing reference: default_joint_pos, with standing_pose overriding the joints it names.
    ids, _, values = resolve_matching_names_values(
      data=cfg.params.get("standing_pose") or {}, list_of_strings=joint_names
    )
    self.standing_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
    self.standing_values = torch.tensor(values, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    weights_standing: dict[str, float],
    weights_walking: dict[str, float] | None = None,
    weights_running: dict[str, float] | None = None,
    walking_threshold: float = 0.05,
    running_threshold: float = 1.0,
    command_name: str | None = None,
    include_yaw: bool = False,
    use_actual_velocity: bool = False,
    vel_threshold: float | None = None,
    max_ext_force: float | None = None,
    standing_pose: dict[str, float] | None = None,
  ) -> torch.Tensor:
    del weights_standing, weights_walking, weights_running, standing_pose
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q_default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    error_sq = torch.square(q - q_default)  # (N, J)
    q_stand = q_default.clone()
    q_stand[:, self.standing_ids] = self.standing_values
    error_sq_standing = torch.square(q - q_stand)

    if command_name is not None:
      if use_actual_velocity:
        term = env.command_manager.get_term(command_name)
        speed = torch.norm(term.filtered_lin_vel[:, :2], dim=-1)  # (N,)
        if include_yaw:
          speed = speed + torch.abs(term.filtered_ang_vel[:, 2])
      else:
        cmd = env.command_manager.get_command(command_name)
        speed = torch.norm(cmd[:, :2], dim=-1)  # (N,)
        if include_yaw:
          speed = speed + torch.abs(cmd[:, 2])
      standing_mask = speed <= walking_threshold
      if vel_threshold is not None and not use_actual_velocity:
        term = env.command_manager.get_term(command_name)
        actual_speed = torch.norm(term.filtered_lin_vel[:, :2], dim=-1)
        if include_yaw:
          actual_speed = actual_speed + torch.abs(term.filtered_ang_vel[:, 2])
        standing_mask = standing_mask & (actual_speed <= vel_threshold)
      if max_ext_force is not None:
        ext_f = asset.data.body_external_force.norm(dim=-1).amax(dim=-1)
        standing_mask = standing_mask & (ext_f < max_ext_force)
      standing = standing_mask.float()
      running = (speed > running_threshold).float()
      walking = 1.0 - standing - running
      return torch.sum(
        error_sq_standing * self.weights_standing * standing.unsqueeze(1)
        + error_sq * (self.weights_walking * walking.unsqueeze(1) + self.weights_running * running.unsqueeze(1)),
        dim=1,
      )
    return torch.sum(error_sq_standing * self.weights_standing.unsqueeze(0), dim=1)


def dof_vel_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize sum of squared joint velocities (use negative weight)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1)


def dof_acc_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize sum of squared joint accelerations (use negative weight)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=-1)


def torques_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize sum of squared actuator torques (booster_gym ``torques``)."""
  asset: Entity = env.scene[asset_cfg.name]
  torques = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(torques), dim=-1)


def power_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize positive mechanical power tau * qd (booster_gym ``power``)."""
  asset: Entity = env.scene[asset_cfg.name]
  torques = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
  joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum((torques * joint_vel).clip(min=0.0), dim=-1)


def orientation_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize non-flat base orientation: sum(projected_gravity_xy²).

  Unbounded quadratic — keeps a strong gradient even at large tilt angles,
  unlike the exp-shaped upright reward which saturates near zero when the
  robot is badly tilted.
  """
  asset: Entity = env.scene[asset_cfg.name]
  if asset_cfg.body_ids:
    body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
    gravity_w = asset.data.gravity_vec_w
    projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)
    xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)
  else:
    xy_squared = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
  return xy_squared


def _bezier_foot_height(
  phi: torch.Tensor,
  swing_height: float | torch.Tensor,
  stance_fraction: float = 0.0,
) -> torch.Tensor:
  """Cubic Bézier foot height profile keyed to gait phase φ ∈ [-π, π].

  x ∈ [0, 0.5]: foot rises from 0 → swing_height (stance → swing).
  x ∈ [0.5, 1]: foot falls from swing_height → 0 (swing → stance).
  At φ=π (standing snap value): x=1.0, height=0 (feet on ground).

  stance_fraction > 0 holds height at 0 for that fraction of the cycle and
  compresses the rise/fall into the centered window x ∈ [s/2, 1 - s/2] (peak
  still at φ=0). With s=0, the swing spans the whole cycle, so two anti-phase
  feet are both targeted off the ground for ~half of it (e.g. both at h/2 at
  x=0.25), which rewards flight phases; s ≥ 0.5 guarantees one planted foot.

  swing_height is a scalar or a tensor broadcastable against phi
  (e.g. (N, 1) for a per-env height).
  """

  def _cubic_bezier(
    y0: torch.Tensor, y1: torch.Tensor, t: torch.Tensor
  ) -> torch.Tensor:
    bezier = t**3 + 3.0 * t**2 * (1.0 - t)
    return y0 + (y1 - y0) * bezier

  x = (phi + math.pi) / (2.0 * math.pi)
  if stance_fraction > 0.0:
    half = 0.5 * stance_fraction
    in_swing = (x > half) & (x < 1.0 - half)
    x = torch.where(in_swing, (x - half) / (1.0 - stance_fraction), torch.zeros_like(x))
  z = torch.zeros_like(phi)
  h = z + swing_height
  rising = _cubic_bezier(z, h, 2.0 * x)
  falling = _cubic_bezier(h, z, 2.0 * x - 1.0)
  return torch.where(x <= 0.5, rising, falling)


def feet_phase(
  env: ManagerBasedRlEnv,
  phase_command_name: str,
  height_sensor_name: str,
  swing_height: float = 0.09,
  tracking_sigma: float = 0.008,
  command_name: str | None = None,
  command_threshold: float = 0.05,
  max_speed: float = 1.5,
  max_yaw_rate: float = 1.0,
  min_height_scale: float = 1.0,
  stance_fraction: float = 0.0,
) -> torch.Tensor:
  """Reward foot height tracking against a cubic Bézier gait profile.

  Reads raw phase angles from the GaitPhaseCommand term (not the cos/sin
  observation) and compares actual terrain-relative foot clearance to the
  Bézier target. When command_name is set, zeroes the reward for standing
  envs (‖cmd_xy‖ ≤ command_threshold)

  height_scale is driven by whichever of linear speed or yaw rate demands the
  higher clearance, so a turn-in-place command still lifts the feet.

  stance_fraction: fraction of each foot's cycle targeted at height 0 (see
  _bezier_foot_height). Default 0 keeps the original full-cycle swing profile.
  """
  gait_term = env.command_manager.get_term(phase_command_name)
  phi = gait_term.phase  # (N, 2), raw angles in [-π, π]
  height_sensor = env.scene[height_sensor_name]
  foot_heights = height_sensor.data.heights  # (N, 2)
  if command_name is not None:
    cmd = env.command_manager.get_command(command_name)
    speed = torch.norm(cmd[:, :2], dim=-1)  # (N,)
    yaw_rate = torch.abs(cmd[:, 2])  # (N,)
    height_scale = torch.clamp(
      torch.maximum(speed / max_speed, yaw_rate / max_yaw_rate),
      min_height_scale,
      1.0,
    )
    expected = _bezier_foot_height(
      phi, swing_height * height_scale.unsqueeze(-1), stance_fraction
    )
  else:
    expected = _bezier_foot_height(phi, swing_height, stance_fraction)
  error = torch.square(foot_heights - expected).sum(dim=-1)
  reward = torch.exp(-error / tracking_sigma)
  if command_name is not None:
    moving = ((speed > command_threshold) | (yaw_rate > command_threshold)).float()
    reward = reward * moving
  return reward


def feet_slip(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  sensor_name: str,
  foot_body_cfg: SceneEntityCfg,
  contact_threshold: float = 0.5,
  yaw_scrub_scale: float = 0.1,
) -> torch.Tensor:
  """Penalize foot sliding AND yaw-pivot scrub while in contact (negative weight).

  Gated on contact (‖force‖ > contact_threshold), not on command, so it discourages
  dragging a planted foot in both walking and standing regimes while leaving the
  policy free to lift a foot to take a recovery step.
  """
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.force is not None
  contact = contact_sensor.data.force.norm(dim=-1) > contact_threshold  # (N, 2)
  asset: Entity = env.scene[asset_cfg.name]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # (N, 2, 2)
  lin_sq = (foot_vel_xy**2).sum(dim=-1)  # (N, 2)
  foot_yaw_rate = asset.data.body_link_ang_vel_w[:, foot_body_cfg.body_ids, 2]  # (N, 2)
  scrub = lin_sq + yaw_scrub_scale * foot_yaw_rate**2  # (N, 2)
  return (scrub * contact.float()).sum(dim=-1)


class action_rate_l2_joints(ManagerTermBase):
  """L2 action-rate penalty restricted to the joints in ``asset_cfg`` (on the raw
  policy output, like mjlab's ``action_rate_l2``).

  Splitting the full-body action-rate lets the arms carry a separate, lighter,
  un-curriculumed penalty than the legs. The penalty curriculum ramps the leg
  action-rate ~10x over training; a single full-body term therefore ramps the arm
  cost too and eventually overwhelms the fixed ``arm_phase`` reward, so the policy
  learns the swing early and unlearns it once the penalty saturates.

  Assumes ``joint_pos`` is the only dimensional action term (``head_perturb`` is
  0-dim), so a raw-action index equals its ``target_ids`` position.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self.action_term = cfg.params.get("action_term", "joint_pos")
    self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    self._idx: torch.Tensor | None = None  # resolved lazily (needs the action term)

  def _resolve(self, term) -> None:
    if self._idx is not None:
      return
    target_ids = term.target_ids.tolist()
    wanted = {int(j) for j in self.asset_cfg.joint_ids}
    ids = [k for k, gid in enumerate(target_ids) if gid in wanted]
    assert ids, (
      f"action_rate_l2_joints: no action joints for {self.asset_cfg.joint_names}"
    )
    self._idx = torch.tensor(ids, device=self.device, dtype=torch.long)

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    am = env.action_manager
    self._resolve(am.get_term(self.action_term))
    diff = am.action[:, self._idx] - am.prev_action[:, self._idx]
    return torch.sum(torch.square(diff), dim=1)


def feet_lateral_distance(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  target: float = 0.2,
  lin_vel_y_threshold: float = 0.1,
) -> torch.Tensor:
  """| |y_left - y_right| - target | in the base frame, only while the lateral
  command is below ``lin_vel_y_threshold`` (Booster Lab's feet lateral distance):
  keeps a nominal stance width when not side-stepping. ``asset_cfg`` names the
  (left, right) foot sites. Use a negative weight."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :3]  # (N, 2, 3)
  rel_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
  rel_b = quat_apply_inverse(asset.data.root_link_quat_w, rel_w)
  error = (rel_b[:, 1].abs() - target).abs()
  cmd = env.command_manager.get_command(command_name)
  return error * (cmd[:, 1].abs() < lin_vel_y_threshold).float()
