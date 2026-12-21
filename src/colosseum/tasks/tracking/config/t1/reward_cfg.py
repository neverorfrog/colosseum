"""Rewards for t1-tracking: BeyondMimic rewards with action_rate_l2 tuned for T1."""

from mjlab.envs.mdp.rewards import action_rate_l2, joint_pos_limits
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp import (
  motion_global_anchor_orientation_error_exp,
  motion_global_anchor_position_error_exp,
  motion_relative_body_orientation_error_exp,
  motion_relative_body_position_error_exp,
  self_collision_cost,
)

from colosseum.tasks.tracking.mdp import (
  motion_relative_body_angular_velocity_error_exp,
  motion_relative_body_linear_velocity_error_exp,
)

rewards: dict[str, RewardTermCfg] = {
  "motion_global_root_pos": RewardTermCfg(
    func=motion_global_anchor_position_error_exp,
    weight=0.5,
    params={"command_name": "motion", "std": 0.3},
  ),
  "motion_global_root_ori": RewardTermCfg(
    func=motion_global_anchor_orientation_error_exp,
    weight=0.5,
    params={"command_name": "motion", "std": 0.4},
  ),
  "motion_body_pos": RewardTermCfg(
    func=motion_relative_body_position_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": 0.3},
  ),
  "motion_body_ori": RewardTermCfg(
    func=motion_relative_body_orientation_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": 0.4},
  ),
  "motion_body_lin_vel": RewardTermCfg(
    func=motion_relative_body_linear_velocity_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": 1.0},
  ),
  "motion_body_ang_vel": RewardTermCfg(
    func=motion_relative_body_angular_velocity_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": 3.14},
  ),
  # mjlab's -0.1 is tuned for the G1; on the T1 it was the largest reward term.
  "action_rate_l2": RewardTermCfg(func=action_rate_l2, weight=-0.05),
  "joint_limit": RewardTermCfg(
    func=joint_pos_limits,
    weight=-10.0,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
  ),
  "self_collisions": RewardTermCfg(
    func=self_collision_cost,
    weight=-10.0,
    params={"sensor_name": "self_collision", "force_threshold": 10.0},
  ),
}
