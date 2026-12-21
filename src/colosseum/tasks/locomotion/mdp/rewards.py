"""Locomotion reward terms."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  quat_apply,
  quat_apply_inverse,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def base_height_penalty(
  env: ManagerBasedRlEnv,
  target_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize base height deviation from a target (use negative weight).

  Quadratic: (base_height - target_height)². Unbounded — keeps gradient even
  at large deviations. Height is measured above the env origin (terrain floor).
  """
  asset: Entity = env.scene[asset_cfg.name]
  base_height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return torch.square(base_height - target_height)


def torque_tiredness_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  effort_limits: dict[str, float],
) -> torch.Tensor:
  """Penalize torque as a fraction of each joint's limit (booster_gym
  ``torque_tiredness``): sum of (tau/tau_max)^2, clipped at 1 per joint.

  ``effort_limits`` maps joint name -> torque limit (Nm).
  """
  asset: Entity = env.scene[asset_cfg.name]
  torques = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
  # joint_ids collapses to slice(None) when the cfg matches every joint.
  names = (
    asset.joint_names[asset_cfg.joint_ids]
    if isinstance(asset_cfg.joint_ids, slice)
    else [asset.joint_names[i] for i in asset_cfg.joint_ids]
  )
  limits = torch.tensor(
    [effort_limits[n] for n in names],
    device=torques.device,
  )
  return torch.sum(torch.square(torques / limits).clip(max=1.0), dim=-1)


def feet_distance_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  min_dist: float = 0.2,
  command_name: str | None = None,
  command_threshold: float = 0.05,
  standing_weight_multiplier: float = 0.0,
  lateral_dominance_threshold: float | None = None,
  lateral_weight_multiplier: float = 1.0,
) -> torch.Tensor:
  """Penalize when feet are closer than min_dist (XY plane).

  Returns a value in [0, 1]: 0 when feet are at least min_dist apart,
  1 when fully overlapping. Normalized so the weight directly sets the
  maximum penalty regardless of min_dist.

  If command_name is given, the penalty is scaled by ``standing_weight_multiplier``
  while standing (linear command magnitude <= command_threshold) and left at its
  base weight while walking. The default 0.0 reproduces the original gated
  behavior (fully off while standing, on while walking). Pass a value > 1 to
  instead make the constraint *stronger* at rest than during gait -- e.g.
  t1_amp's mocap has the discriminator pulling toward an authentically narrow
  human standing stance (measured ~0.135m mean across the corpus's near-zero-
  velocity frames), well under this term's usual 0.2m margin, so a plain
  uniform weight lets AMP win that tug-of-war; boosting it only at rest keeps
  gait unaffected while asserting a firmer floor specifically when standing.

  ``lateral_dominance_threshold`` (off by default) additionally scales the
  (already regime-adjusted) penalty by ``lateral_weight_multiplier`` whenever
  ``|cmd_y| / (|cmd_x| + |cmd_y|)`` exceeds it -- a deliberate sidestep, not
  ordinary forward/backward walking or a turn. Real human side-stepping (this
  repo's own mocap) brings the feet in close during the crossover/gather phase,
  down to ~4cm, well under this term's usual 0.2m floor -- keeping the floor at
  its walking-time weight there would forbid the technique AMP is trying to
  teach. Only affects the walking bucket, so the standing boost above is
  unaffected by this parameter.
  """
  asset: Entity = env.scene[asset_cfg.name]
  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :3]  # (N, 2, 3)
  base_pos_w = asset.data.root_link_pos_w[:, :3].unsqueeze(1)  # (N, 1, 3)
  quat_w = asset.data.root_link_quat_w  # (N, 4)
  quat_conj = torch.cat([quat_w[:, :1], -quat_w[:, 1:]], dim=-1)

  left_b = quat_apply(quat_conj, foot_pos_w[:, 0] - base_pos_w[:, 0])  # (N, 3)
  right_b = quat_apply(quat_conj, foot_pos_w[:, 1] - base_pos_w[:, 0])  # (N, 3)
  dist = (left_b[:, 1] - right_b[:, 1]).abs()  # Y axis
  penalty = (min_dist - dist).clamp(min=0.0) / min_dist

  if command_name is not None:
    cmd = env.command_manager.get_command(command_name)
    walking = (torch.norm(cmd[:, :2], dim=-1) > command_threshold).float()
    multiplier = walking + (1.0 - walking) * standing_weight_multiplier

    if lateral_dominance_threshold is not None:
      lin_x = cmd[:, 0].abs()
      lin_y = cmd[:, 1].abs()
      dominance = lin_y / (lin_x + lin_y + 1e-6)
      lateral = (dominance > lateral_dominance_threshold).float()
      multiplier = multiplier * (1.0 - lateral) + multiplier * lateral * lateral_weight_multiplier

    penalty = penalty * multiplier

  return penalty


def foot_orientation_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize feet tilted away from flat in world frame.

  Projects gravity into each foot's local frame. A flat foot gives XY components
  of zero; any tilt (from hip roll, knee valgus, ankle — any joint in the chain)
  makes them nonzero. Captures what ankle-angle-based pose rewards miss.
  """
  asset: Entity = env.scene[asset_cfg.name]
  foot_quats = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # (N, K, 4)
  gravity_w = asset.data.gravity_vec_w  # (3,)
  penalty = torch.zeros(foot_quats.shape[0], device=foot_quats.device)
  for i in range(foot_quats.shape[1]):
    g_local = quat_apply_inverse(foot_quats[:, i], gravity_w)  # (N, 3)
    penalty = penalty + g_local[:, :2].square().sum(dim=-1).sqrt()
  return penalty


def feet_yaw_diff_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize the yaw difference between the two feet (use negative weight).

  Keeps the feet parallel (no splay / toe-in / toe-out relative to each other).
  The signed yaw difference is wrapped to (-pi, pi] so a half-turn apart is the
  maximum penalty, then squared. Port of `_reward_feet_yaw_diff` in t1.py.
  """
  asset: Entity = env.scene[asset_cfg.name]
  foot_quats = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # (N, 2, 4)
  _, _, yaw_l = euler_xyz_from_quat(foot_quats[:, 0])
  _, _, yaw_r = euler_xyz_from_quat(foot_quats[:, 1])
  diff = (yaw_l - yaw_r + math.pi) % (2 * math.pi) - math.pi
  return diff.square()


def feet_yaw_mean_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize mean foot yaw deviating from the base heading (use negative weight).

  Keeps both feet pointing where the torso points. Complements feet_yaw_diff,
  which only keeps the feet parallel to *each other* and is blind to a shared
  toe-out or an in-place yaw pivot of the whole stance. Port of
  `_reward_feet_yaw_mean` in t1.py.
  """
  asset: Entity = env.scene[asset_cfg.name]
  foot_quats = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # (N, 2, 4)
  _, _, yaw_l = euler_xyz_from_quat(foot_quats[:, 0])
  _, _, yaw_r = euler_xyz_from_quat(foot_quats[:, 1])
  # Mean foot yaw, with a half-turn correction when the two yaws straddle ±π.
  feet_yaw_mean = 0.5 * (yaw_l + yaw_r) + math.pi * ((yaw_r - yaw_l).abs() > math.pi)
  _, _, base_yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
  diff = (base_yaw - feet_yaw_mean + math.pi) % (2 * math.pi) - math.pi
  return diff.square()


def feet_swing(
  env: ManagerBasedRlEnv,
  phase_command_name: str,
  sensor_name: str,
  swing_period: float = 0.2,
  contact_threshold: float = 0.1,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Reward feet being off the ground during their swing phases.
  Complements feet_phase by providing a strong, unambiguous gradient for
  basic foot clearance, while feet_phase refines the height trajectory.
  """
  gait_term = env.command_manager.get_term(phase_command_name)
  phi = gait_term.phase  # (N, 2), raw angles in [-π, π]
  phase_01 = (phi + math.pi) / (2.0 * math.pi)  # (N, 2): 0.5=peak swing

  left_swing = (phase_01[:, 0] - 0.5).abs() < 0.5 * swing_period
  right_swing = (phase_01[:, 1] - 0.5).abs() < 0.5 * swing_period

  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.force is not None
  in_air = contact_sensor.data.force.norm(dim=-1) < contact_threshold  # (N, 2)

  reward = (left_swing & in_air[:, 0]).float() + (right_swing & in_air[:, 1]).float()

  if command_name is not None:
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.norm(cmd[:, :2], dim=-1) > command_threshold).float()
    reward = reward * moving

  return reward


def feet_vel_z_standing(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize vertical foot velocity while standing (negative weight).

  At zero command the gait phase is snapped to stance and feet_swing/feet_phase
  are gated off, so nothing otherwise discourages the policy from lifting a foot;
  the velocity-tracking reward reads an EMA velocity, so a lift-and-replace step
  (net ~0) scores the same as truly standing. With the 1 s estimator window the
  latent also lags a stop command, so the policy tends to keep stepping in place.
  Penalizing foot-lift velocity when the command is ~zero makes standing strictly
  cheaper than marching, without touching the walking gait (gated off once
  moving). Mirrors booster_gym's feet_vel_z term (shipped there at scale 0).

  ``standing`` matches GaitPhaseCommand's gate exactly (both ‖v_xy‖ and |ω_z|
  below threshold) so a turn-in-place command still frees the feet to step.
  """
  asset: Entity = env.scene[asset_cfg.name]
  foot_vel_z = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]  # (N, 2)
  cmd = env.command_manager.get_command(command_name)
  moving = (torch.norm(cmd[:, :2], dim=-1) > command_threshold) | (
    cmd[:, 2].abs() > command_threshold
  )
  standing = (~moving).float()  # (N,)
  return (foot_vel_z**2).sum(dim=-1) * standing


def arm_phase(
  env: ManagerBasedRlEnv,
  phase_command_name: str,
  asset_cfg: SceneEntityCfg,
  swing_amplitude: float | Sequence[float] = 0.25,
  max_speed: float = 1.5,
  max_yaw_rate: float = 1.0,
  tracking_sigma: float = 0.05,
  command_name: str | None = None,
  forward_bias: float = 0.0,
) -> torch.Tensor:
  """Reward sagittal arm joints tracking a cosine arm-swing profile.

  Contralateral coupling: left arm tracks right foot phase, right arm tracks
  left foot phase.
      target = q_default - amplitude(speed) * cos(warp(phi_contralateral))

  The oscillation is centered on the default pose (-cos sweeps [-1, +1]), so each
  joint swings q_default ± amplitude — q_default is the swing center, never an
  edge. A forward walking posture belongs in HOME_QPOS, not here.

  amplitude and tracking_sigma both scale with speed_scale, driven by whichever
  of linear speed or yaw rate demands the higher ramp (up to max_speed /
  max_yaw_rate respectively), so a turn-in-place command still swings the arms.
  The reward itself is scaled by the same speed_scale, so it fades continuously
  to zero at standstill instead of switching off at a threshold — no discontinuity
  for the policy to jerk against on stop.

  forward_bias in (-1, 1) warps phi via ``phi - forward_bias * sin(phi)`` before
  the cosine, without changing the peak amplitudes. At forward_bias > 0 the warp
  derivative (1 - forward_bias*cos(phi)) is smaller near phi=0 (target = q_default
  - amplitude, the forward extreme per the negative-pitch-is-forward convention)
  and larger near phi=pi (the backward extreme), so the arm dwells longer near
  the forward position and swings back faster -- a forward-prolonged gait swing
  instead of a symmetric one. 0.0 (default) keeps the original symmetric profile.

  asset_cfg must resolve sagittal arm joints ordered in (left, right) pairs, e.g.
  [Left_Shoulder_Pitch, Right_Shoulder_Pitch, Left_Elbow_Pitch, Right_Elbow_Pitch],
  matching gait phase order (left=0, right=1). swing_amplitude is either a scalar
  (uniform) or a per-joint sequence in that joint order (e.g. larger for shoulder,
  smaller for elbow).
  """
  gait_term = env.command_manager.get_term(phase_command_name)
  phi = gait_term.phase  # (N, 2): col0=left foot, col1=right foot

  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]  # (N, J)
  q_default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]  # (N, J)

  # (left, right) pairs -> even joints track right foot (col 1), odd track left (0).
  n_joints = q.shape[-1]
  contra_idx = [1 - (j % 2) for j in range(n_joints)]
  phi_contra = phi[:, contra_idx]  # (N, J)
  if forward_bias != 0.0:
    phi_contra = phi_contra - forward_bias * torch.sin(phi_contra)

  amplitude = torch.as_tensor(
    swing_amplitude, dtype=q.dtype, device=q.device
  )  # (J,) or ()

  if command_name is not None:
    cmd = env.command_manager.get_command(command_name)
    speed = torch.norm(cmd[:, :2], dim=-1)  # (N,)
    yaw_rate = torch.abs(cmd[:, 2])  # (N,)
    speed_scale = torch.clamp(
      torch.maximum(speed / max_speed, yaw_rate / max_yaw_rate), 0.0, 1.0
    )  # (N,)
    effective_amplitude = speed_scale.unsqueeze(-1) * amplitude  # (N, J) or (N, 1)
    effective_sigma = tracking_sigma / (
      1.0 + speed_scale
    )  # (N,), tighter at high speed
  else:
    effective_amplitude = amplitude
    effective_sigma = tracking_sigma

  target = q_default - effective_amplitude * torch.cos(phi_contra)  # (N, 2)
  error = torch.sum(torch.square(q - target), dim=-1)  # (N,)
  reward = torch.exp(-error / effective_sigma)  # (N,)

  if command_name is not None:
    reward = reward * speed_scale
  return reward


def track_lin_vel_axis_filtered(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  axis: int | None,
  std_at_rest: float | None = None,
  relative_std: float = 0.75,
  progress_weight: float = 0.0,
  std_per_yaw_rate: float = 0.0,
  z_std: tuple[float, float, float] | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track one linear velocity axis (0=x, 1=y) with the EMA-filtered velocity.

  Per-axis split of ``track_linear_velocity_filtered``, mirroring booster_gym's
  separate ``tracking_lin_vel_x`` / ``tracking_lin_vel_y``: each axis earns
  reward and gradient independently instead of multiplying inside one kernel,
  so a large error on one axis doesn't zero the learning signal on the others.

  With ``std_at_rest`` left ``None``, ``std`` is a fixed tolerance regardless of
  commanded speed. Passing ``std_at_rest``: the tolerance grows with the commanded speed,
  ``sigma = clamp(relative_std * |cmd_xy|, std_at_rest, std)`` -- ``std`` is the
  ceiling here, ``std_at_rest`` the floor used near zero command. A fixed std
  makes high-speed commands reward-equivalent to standing still (both land near
  ``exp(-large)`` if the achieved velocity is out of the fixed narrow band), so
  the policy has no gradient pushing it past whatever speed the floor std
  already rewards -- confirmed on run 20260922_165619, which stalls near 0.3
  m/s forward velocity despite commands up to 2 m/s.

  ``clamp(1 - |error| / max(|cmd_xy|, std_at_rest), 0, 1)``: it falls linearly
  with the error, so moving toward the command pays even where the exponential
  kernel is already flat (e.g. standing still under a fast command).

  ``std_per_yaw_rate`` > 0 raises the ``std_at_rest`` floor with ``|cmd_yaw|``, up to
  ``std``, so the sway of turning in place does not cost what turning earns.
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  filtered = env.command_manager.get_term(command_name).filtered_lin_vel
  if axis is None:
    error = torch.square(command[:, :2] - filtered[:, :2]).sum(-1)
  else:
    error = torch.square(command[:, axis] - filtered[:, axis])
  cmd_norm = torch.norm(command[:, :2], dim=-1)
  floor = torch.full_like(cmd_norm, std_at_rest if std_at_rest is not None else std)
  if std_per_yaw_rate > 0.0:
    floor = torch.maximum(floor, (std_per_yaw_rate * command[:, 2].abs()).clamp(max=std))
  if std_at_rest is None:
    sigma = std
  else:
    sigma = torch.maximum(relative_std * cmd_norm, floor).clamp(max=std)
  exponent = error / sigma**2
  if z_std is not None:
    asset: Entity = env.scene[asset_cfg.name]
    vz_sq = torch.square(asset.data.root_link_lin_vel_b[:, 2])
    z_lo, z_rel, z_hi = z_std
    z_floor = torch.full_like(cmd_norm, z_lo)
    if std_per_yaw_rate > 0.0:
      z_floor = torch.maximum(z_floor, (std_per_yaw_rate * command[:, 2].abs()).clamp(max=z_hi))
    sigma_z = torch.maximum(z_rel * cmd_norm, z_floor).clamp(max=z_hi)
    exponent = exponent + vz_sq / sigma_z**2
  tracking = torch.exp(-exponent)
  if progress_weight <= 0.0:
    return tracking
  progress = (1.0 - error.sqrt() / torch.maximum(cmd_norm, floor)).clamp(0.0, 1.0)
  return (1.0 - progress_weight) * tracking + progress_weight * progress


def track_ang_vel_yaw_filtered(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  std_at_rest: float | None = None,
  relative_std: float = 0.75,
  progress_weight: float = 0.0,
  use_pelvis: bool = False,
  pelvis_turn_ramp: float = 0.25,
) -> torch.Tensor:
  """Track commanded yaw rate only, with the EMA-filtered angular velocity.

  When ``use_pelvis=True`` and the command term tracks ``filtered_pelvis_ang_vel``,
  blends from trunk-only tracking at ``cmd_yaw=0`` to ``min(r_trunk, r_pelvis)``
  above ``pelvis_turn_ramp``, preventing waist-only twisting on planted feet.
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  term = env.command_manager.get_term(command_name)
  cmd_norm = torch.abs(command[:, 2])
  if std_at_rest is None:
    sigma = std
  else:
    sigma = torch.clamp(relative_std * cmd_norm, min=std_at_rest, max=std)
  floor = std_at_rest if std_at_rest is not None else std

  def _kernel(wz: torch.Tensor) -> torch.Tensor:
    z_error = torch.square(command[:, 2] - wz)
    tracking = torch.exp(-z_error / sigma**2)
    if progress_weight <= 0.0:
      return tracking
    progress = (1.0 - z_error.sqrt() / cmd_norm.clamp(min=floor)).clamp(0.0, 1.0)
    return (1.0 - progress_weight) * tracking + progress_weight * progress

  r_trunk = _kernel(term.filtered_ang_vel[:, 2])
  if not use_pelvis:
    return r_trunk
  r_pelvis = _kernel(term.filtered_pelvis_ang_vel[:, 2])
  turn_w = (cmd_norm / pelvis_turn_ramp).clamp(0.0, 1.0)
  return (1.0 - turn_w) * r_trunk + turn_w * torch.minimum(r_trunk, r_pelvis)


def lin_vel_z_filtered_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor:
  """Penalize vertical base velocity (EMA-filtered), booster_gym's lin_vel_z.

  Replaces the vz term that used to sit inside the combined tracking kernel.
  """
  filtered = env.command_manager.get_term(command_name).filtered_lin_vel
  return torch.square(filtered[:, 2])
