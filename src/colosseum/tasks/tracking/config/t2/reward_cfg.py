"""Rewards for t2-tracking: BeyondMimic tracking + smoothness, waist/standing
regularization, and base-fall penalty."""

from mjlab.envs.mdp.rewards import action_acc_l2, action_rate_l2, joint_pos_limits
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp import (
  motion_global_anchor_orientation_error_exp,
  motion_global_anchor_position_error_exp,
  motion_relative_body_orientation_error_exp,
  motion_relative_body_position_error_exp,
  self_collision_cost,
)

from colosseum.mdp.rewards import dof_acc_penalty, torques_penalty
from colosseum.tasks.tracking.mdp import (
  joint_deviation_l2,
  motion_joint_pos_l2,
  motion_relative_body_angular_velocity_error_exp,
  motion_relative_body_linear_velocity_error_exp,
  motion_standing_joint_pos_l2,
  motion_standing_joint_vel_l2,
  terminated_terms_penalty,
)

_ACTUATED_JOINTS = SceneEntityCfg(
  "robot", joint_names=("^(?!aa_head_yaw_joint$|head_pitch_joint$|.*_wrist_.*).*$",)
)
_WAIST_JOINTS = SceneEntityCfg("robot", joint_names=(".*waist.*",))

rewards: dict[str, RewardTermCfg] = {
  # =======================
  # Motion tracking
  # =======================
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
  # =======================
  # Smoothness & effort
  # =======================
  "action_rate_l2": RewardTermCfg(func=action_rate_l2, weight=-1e-1),
  "action_acc_l2": RewardTermCfg(func=action_acc_l2, weight=-1.5e-2),
  "dof_acc": RewardTermCfg(
    func=dof_acc_penalty, weight=-2.5e-7, params={"asset_cfg": _ACTUATED_JOINTS}
  ),
  "torques": RewardTermCfg(
    func=torques_penalty, weight=-1e-5, params={"asset_cfg": _ACTUATED_JOINTS}
  ),
  # =======================
  # Waist & standing phase
  # =======================
  "waist_ref_pos": RewardTermCfg(
    func=motion_joint_pos_l2,
    weight=-1.5,
    params={"command_name": "motion", "asset_cfg": _WAIST_JOINTS},
  ),
  "waist_default_pos": RewardTermCfg(
    func=joint_deviation_l2,
    weight=-0.2,
    params={"asset_cfg": _WAIST_JOINTS},
  ),
  "standing_joint_vel": RewardTermCfg(
    func=motion_standing_joint_vel_l2,
    weight=-0.03,
    params={"command_name": "motion", "asset_cfg": _ACTUATED_JOINTS},
  ),
  "standing_pose_ref": RewardTermCfg(
    func=motion_standing_joint_pos_l2,
    weight=-0.5,
    params={"command_name": "motion", "asset_cfg": _ACTUATED_JOINTS},
  ),
  # =======================
  # Limits, collisions & falls
  # =======================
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
  "fall_penalty": RewardTermCfg(
    func=terminated_terms_penalty,
    weight=-250.0,
    params={"term_names": ("anchor_pos", "anchor_ori")},
  ),
}
