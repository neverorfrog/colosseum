"""Observations for t2-tracking-supermimic (clean Stage-I world-model + goal layout)."""

from mjlab.envs.mdp.observations import (
  builtin_sensor,
  joint_pos_rel,
  joint_vel_rel,
  last_action,
  projected_gravity,
)
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from colosseum.tasks.tracking.mdp import (
  joint_pos_abs,
  joint_vel_abs,
  motion_anchor_ori_window_b,
  motion_anchor_pos_window_b,
  motion_command_window,
  root_ang_vel_w,
  root_lin_vel_w,
  root_pos_rel_origin,
  root_quat_w,
)

actor_terms: dict[str, ObservationTermCfg] = {
  "projected_gravity": ObservationTermCfg(func=projected_gravity),
  "base_ang_vel": ObservationTermCfg(
    func=builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
  ),
  "joint_pos": ObservationTermCfg(func=joint_pos_rel, params={"biased": True}),
  "joint_vel": ObservationTermCfg(func=joint_vel_rel),
  "actions": ObservationTermCfg(func=last_action),
}

full_state_terms: dict[str, ObservationTermCfg] = {
  "root_pos": ObservationTermCfg(func=root_pos_rel_origin),
  "root_ori": ObservationTermCfg(func=root_quat_w),
  "joint_pos": ObservationTermCfg(func=joint_pos_abs),
  "root_lin_vel": ObservationTermCfg(func=root_lin_vel_w),
  "root_ang_vel": ObservationTermCfg(func=root_ang_vel_w),
  "joint_vel": ObservationTermCfg(func=joint_vel_abs),
}

goal_terms: dict[str, ObservationTermCfg] = {
  "command": ObservationTermCfg(func=motion_command_window),
  "motion_anchor_pos_b": ObservationTermCfg(func=motion_anchor_pos_window_b),
  "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_window_b),
}


def observations() -> dict[str, ObservationGroupCfg]:
  return {
    "actor": ObservationGroupCfg(
      terms=actor_terms, concatenate_terms=True, enable_corruption=False
    ),
    "full_state": ObservationGroupCfg(
      terms=full_state_terms, concatenate_terms=True, enable_corruption=False
    ),
    "goal": ObservationGroupCfg(
      terms=goal_terms, concatenate_terms=True, enable_corruption=False
    ),
  }
