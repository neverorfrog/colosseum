"""Custom reward terms for motion tracking tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.mdp.rewards import _get_body_indexes
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _to_robot_heading(command: MotionCommand, vec_w: torch.Tensor) -> torch.Tensor:
  """Rotate world-frame reference vectors by the live anchor yaw offset.

  Ported from mjlab_research (PR #1274): computing the yaw offset here rather than
  from the cached relative-pose buffer avoids a one-step yaw lag during fast spins.
  """
  yaw = yaw_quat(quat_mul(command.robot_anchor_quat_w, quat_inv(command.anchor_quat_w)))
  return quat_apply(yaw[:, None].expand(-1, vec_w.shape[1], -1), vec_w)


def motion_relative_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """Heading-relative body linear velocity tracking (mjlab_research PR #1274)."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      _to_robot_heading(command, command.body_lin_vel_w[:, body_indexes])
      - command.robot_body_lin_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """Heading-relative body angular velocity tracking (mjlab_research PR #1274)."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      _to_robot_heading(command, command.body_ang_vel_w[:, body_indexes])
      - command.robot_body_ang_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_ee_point_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...],
  top_offset: float,
) -> torch.Tensor:
  """Holosoma-SM's EE points: ``body_names`` plus a point ``top_offset`` m up the anchor's
  z axis, in the re-anchored frame of the body-position term."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  anchor = command.motion_anchor_body_index
  up = command.body_pos_w.new_tensor([0.0, 0.0, top_offset])

  def points(pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    top = pos[:, anchor] + quat_apply(quat[:, anchor], up.expand_as(pos[:, anchor]))
    return torch.cat([pos[:, body_indexes], top[:, None]], dim=1)

  error = torch.sum(
    torch.square(
      points(command.body_pos_relative_w, command.body_quat_relative_w)
      - points(command.robot_body_pos_w, command.robot_body_quat_w)
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """World-frame body linear velocity tracking (removed from mjlab's research branch)."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """World-frame body angular velocity tracking (removed from mjlab's research branch)."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_joint_pos_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared joint-position error against the reference clip on ``asset_cfg.joint_ids``."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q_ref = command.joint_pos[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(q - q_ref), dim=-1)


def joint_deviation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared joint-position deviation from ``default_joint_pos`` on ``asset_cfg.joint_ids``."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q_default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(q - q_default), dim=-1)


def _standing_gate(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  ref_speed_scale: float,
  robot_speed_scale: float,
) -> torch.Tensor:
  """Smooth gate in (0, 1] that is ~1 when the reference frame is quiet and the robot
  is not mid-recovery from a push.

  Uses both reference anchor speed and reference joint velocities (which the actor
  directly observes in ``command`` and ``motion_lookahead``), so in-place upper-body
  motions are not mistaken for standing. Attenuates with actual robot planar speed so
  standing penalties do not fight push recovery.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  asset: Entity = env.scene[asset_cfg.name]
  v_ref = torch.linalg.norm(command.anchor_lin_vel_w, dim=-1)
  w_ref = torch.linalg.norm(command.anchor_ang_vel_w, dim=-1)
  jv_ref_rms = torch.sqrt(
    torch.mean(torch.square(command.joint_vel[:, asset_cfg.joint_ids]), dim=-1)
  )
  ref_activity = v_ref + 0.5 * w_ref + 0.25 * jv_ref_rms
  ref_still = torch.exp(-ref_activity / ref_speed_scale)
  robot_xy_speed = torch.linalg.norm(asset.data.root_link_lin_vel_w[:, :2], dim=-1)
  not_pushed = torch.exp(-robot_xy_speed / robot_speed_scale)
  return ref_still * not_pushed


def motion_standing_joint_vel_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ref_speed_scale: float = 0.15,
  robot_speed_scale: float = 0.35,
) -> torch.Tensor:
  """Penalize joint velocities during quiet standing phases of the reference clip."""
  asset: Entity = env.scene[asset_cfg.name]
  gate = _standing_gate(
    env, command_name, asset_cfg, ref_speed_scale, robot_speed_scale
  )
  qd_sq = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1)
  return qd_sq * gate


def motion_standing_joint_pos_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ref_speed_scale: float = 0.15,
  robot_speed_scale: float = 0.35,
) -> torch.Tensor:
  """Penalize joint deviation from the reference pose during quiet standing phases."""
  gate = _standing_gate(
    env, command_name, asset_cfg, ref_speed_scale, robot_speed_scale
  )
  return motion_joint_pos_l2(env, command_name, asset_cfg) * gate


def terminated_terms_penalty(
  env: ManagerBasedRlEnv,
  term_names: tuple[str, ...],
) -> torch.Tensor:
  """1.0 on steps where any listed termination term fired (use a negative weight).

  Lets tracking penalize base falls (``anchor_pos``, ``anchor_ori``) without penalizing
  limb-height tracking misses (``ee_body_pos``) or clean timeouts. Silently ignores term
  names not present in the current env (e.g. ``evaluation.py`` overrides terminations).
  """
  fired = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  active = env.termination_manager.active_terms
  for name in term_names:
    if name in active:
      fired |= env.termination_manager.get_term(name)
  return fired.float()
