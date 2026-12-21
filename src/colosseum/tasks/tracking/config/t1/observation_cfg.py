"""Observations for t1-tracking."""

from mjlab.envs.mdp.observations import (
  builtin_sensor,
  joint_pos_rel,
  joint_vel_rel,
  last_action,
  projected_gravity,
)
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp import (
  generated_commands,
  motion_anchor_ori_b,
  motion_anchor_pos_b,
  robot_body_ori_b,
  robot_body_pos_b,
)
from mjlab.utils.noise import NoiseModelWithAdditiveBiasCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from colosseum.robots.t1.constants import JOINT_NAMES
from colosseum.tasks.tracking.mdp import motion_lookahead

HISTORY = 10
LOOKAHEAD_OFFSETS = (10, 25, 45)

_JOINTS = SceneEntityCfg("robot", joint_names=tuple(JOINT_NAMES), preserve_order=True)
_DELAY = {"delay_min_lag": 0, "delay_max_lag": 3, "delay_update_period": 1500}

actor_terms: dict[str, ObservationTermCfg] = {
  "command": ObservationTermCfg(
    func=generated_commands, params={"command_name": "motion"}
  ),
  "motion_anchor_ori_b": ObservationTermCfg(
    func=motion_anchor_ori_b,
    params={"command_name": "motion"},
    noise=Unoise(n_min=-0.05, n_max=0.05),
    **_DELAY,
  ),
  "projected_gravity": ObservationTermCfg(
    func=projected_gravity,
    noise=Unoise(n_min=-0.05, n_max=0.05),
    **_DELAY,
  ),
  "base_ang_vel": ObservationTermCfg(
    func=builtin_sensor,
    params={"sensor_name": "robot/imu_ang_vel"},
    noise=NoiseModelWithAdditiveBiasCfg(
      noise_cfg=Unoise(n_min=-0.2, n_max=0.2),
      bias_noise_cfg=Unoise(n_min=-0.02, n_max=0.02, operation="abs"),
    ),
    **_DELAY,
  ),
  "joint_pos": ObservationTermCfg(
    func=joint_pos_rel,
    params={"asset_cfg": _JOINTS, "biased": True},
    noise=Unoise(n_min=-0.01, n_max=0.01),
    **_DELAY,
  ),
  "joint_vel": ObservationTermCfg(
    func=joint_vel_rel,
    params={"asset_cfg": _JOINTS},
    noise=Unoise(n_min=-0.5, n_max=0.5),
    **_DELAY,
  ),
  "actions": ObservationTermCfg(func=last_action),
  "motion_lookahead": ObservationTermCfg(
    func=motion_lookahead,
    params={"command_name": "motion", "offsets": LOOKAHEAD_OFFSETS},
  ),
}

critic_terms: dict[str, ObservationTermCfg] = {
  "command": ObservationTermCfg(
    func=generated_commands, params={"command_name": "motion"}
  ),
  "motion_anchor_pos_b": ObservationTermCfg(
    func=motion_anchor_pos_b, params={"command_name": "motion"}
  ),
  "motion_anchor_ori_b": ObservationTermCfg(
    func=motion_anchor_ori_b, params={"command_name": "motion"}
  ),
  "body_pos": ObservationTermCfg(
    func=robot_body_pos_b, params={"command_name": "motion"}
  ),
  "body_ori": ObservationTermCfg(
    func=robot_body_ori_b, params={"command_name": "motion"}
  ),
  "base_lin_vel": ObservationTermCfg(
    func=builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
  ),
  "base_ang_vel": ObservationTermCfg(
    func=builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
  ),
  "joint_pos": ObservationTermCfg(func=joint_pos_rel),
  "joint_vel": ObservationTermCfg(func=joint_vel_rel),
  "actions": ObservationTermCfg(func=last_action),
}


def observations(play: bool = False) -> dict[str, ObservationGroupCfg]:
  return {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=not play,
      history_length=HISTORY,
      flatten_history_dim=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }
