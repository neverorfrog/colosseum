import math
import re

from mjlab.envs.mdp import (
  action_rate_l2,
  is_alive,
  joint_pos_limits,
)
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import (
  body_angular_velocity_penalty,
  soft_landing,
)

from colosseum.mdp.rewards import (
  dof_acc_penalty,
  dof_vel_penalty,
  feet_phase,
  feet_slip,
  orientation_penalty,
  pose_deviation_penalty,
  power_penalty,
  torques_penalty,
)
from colosseum.tasks.locomotion.mdp.rewards import (
  arm_phase,
  base_height_penalty,
  feet_distance_penalty,
  feet_swing,
  feet_vel_z_standing,
  feet_yaw_diff_penalty,
  feet_yaw_mean_penalty,
  foot_orientation_penalty,
  lin_vel_z_filtered_penalty,
  torque_tiredness_penalty,
  track_ang_vel_yaw_filtered,
  track_lin_vel_axis_filtered,
)
from colosseum.robots.t2.actuators import ACTUATOR_PARAMETERS
from colosseum.robots.t2.constants import (
  BASE_BODY_NAME,
  FOOT_BODY_NAMES,
  FOOT_SITE_NAMES,
  JOINT_NAMES,
)

_HEAD_JOINTS = ("aa_head_yaw_joint", "head_pitch_joint")

LEG_JOINT_PATTERNS = (".*hip.*", ".*knee.*", ".*ankle.*")

# Built from the real actuated-joint list (all 31 joints in the serial model
# are actuated -- see robots/t2/actuators.py), same pattern as T1's blanket
# "everything except head" regex, just spelled out explicitly.
ALL_JOINTS_PATTERNS = tuple(
  re.escape(n) for n in JOINT_NAMES if n not in _HEAD_JOINTS
)

# Serial model has no ball joints (that was a parallel-linkage-only DOF), so
# this is a no-op match-everything pattern -- kept for parity with joint_pos_limits'
# signature, not because anything needs excluding anymore.
NON_BALL_JOINTS_PATTERNS = (r"^(?!.*_ball$).*$",)

# Leg torque limits (Nm), read directly from the real actuator data (T2 ships
# its own tuned effort limits -- see robots/t2/actuators.py -- unlike T1 where
# these were retyped from a separate booster_gym URDF reference).
LEG_EFFORT_LIMITS = {
  name: gains.effort_limit
  for name, gains in ACTUATOR_PARAMETERS.items()
  if any(k in name for k in ("hip", "knee", "ankle"))
}

rewards = {
  # =======================
  # Task Tracking Rewards
  # =======================
  # Per-axis kernels (booster_gym form): each axis earns reward and gradient
  # independently. The combined-product form (track_*_velocity_filtered) zeroes
  # the gradient on every axis whenever one axis is far off.
  "track_lin_vel_x": RewardTermCfg(
    func=track_lin_vel_axis_filtered,
    weight=4.0,
    params={"command_name": "twist", "std": math.sqrt(0.25), "axis": 0},
  ),
  "track_lin_vel_y": RewardTermCfg(
    func=track_lin_vel_axis_filtered,
    weight=4.0,
    params={"command_name": "twist", "std": math.sqrt(0.25), "axis": 1},
  ),
  "track_ang_vel_yaw": RewardTermCfg(
    func=track_ang_vel_yaw_filtered,
    weight=2.0,
    params={"command_name": "twist", "std": math.sqrt(0.25)},
  ),
  "feet_swing": RewardTermCfg(
    func=feet_swing,
    weight=3.0,
    params={
      "phase_command_name": "gait_phase",
      "sensor_name": "feet_ground_contact",
      "swing_period": 0.2,
      "contact_threshold": 0.1,
      "command_name": "twist",
      "command_threshold": 0.05,
    },
  ),
  # swing_height scaled from T1's 0.12 by T2's standing-height ratio
  # (~1.02 / 0.72 ~= 1.42) as a first-pass estimate -- not physically derived,
  # needs empirical retuning once the robot is actually walking in sim.
  # stance_fraction=0.6: each foot is targeted on the ground for 60% of its
  # cycle, so the anti-phase feet get 20% double support and never a shared
  # flight phase. With the default 0, both feet were targeted >2cm up for 52%
  # of the cycle, and run 20260911_111951 learned to hop.
  "feet_phase": RewardTermCfg(
    func=feet_phase,
    weight=3.0,
    params={
      "phase_command_name": "gait_phase",
      "height_sensor_name": "foot_height_scan",
      "swing_height": 0.17,
      "stance_fraction": 0.6,
      "tracking_sigma": 0.001,
      "command_name": "twist",
      "command_threshold": 0.05,
      "max_speed": 1.25,
      "min_height_scale": 0.8,
    },
  ),
  "arm_phase": RewardTermCfg(
    func=arm_phase,
    weight=3.0,
    params={
      "phase_command_name": "gait_phase",
      # (left, right) pairs; shoulder swings wide, elbow follows with a smaller
      # amplitude. swing_amplitude carried over from T1 as a first-pass value
      # (not re-derived for T2's arm lengths) -- wrist joints are excluded, same
      # as T1's arm_phase only covers shoulder/elbow.
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=(
          "left_shoulder_pitch_joint",
          "right_shoulder_pitch_joint",
          "left_elbow_pitch_joint",
          "right_elbow_pitch_joint",
        ),
        # Keep (left, right) pair order; otherwise ids resolve to global-index
        # order [L_Sh, L_El, R_Sh, R_El], breaking contralateral pairing.
        preserve_order=True,
      ),
      "swing_amplitude": (1.1, 1.1, 0.6, 0.6),
      "max_speed": 1.25,
      "tracking_sigma": 0.1,
      "command_name": "twist",
    },
  ),
  "alive": RewardTermCfg(
    func=is_alive,
    weight=0.25,
  ),
  # =========================
  # Regularization penalties
  # =========================
  "penalty_landing": RewardTermCfg(
    func=soft_landing,
    weight=-0.02,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "command_threshold": 0.05,
    },
  ),
  "penalty_body_ang_vel": RewardTermCfg(
    func=body_angular_velocity_penalty,
    weight=-2.0,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY_NAME))},
  ),
  "penalty_lin_vel_z": RewardTermCfg(
    func=lin_vel_z_filtered_penalty,
    weight=-0.1,
    params={"command_name": "twist"},
  ),
  "penalty_orientation": RewardTermCfg(
    func=orientation_penalty,
    weight=-30.0,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY_NAME))},
  ),
  # HOME_QPOS (straight legs) trunk height is 0.977 (FK, feet on floor; the old
  # bent-knee home gave 0.976), so the old 0.88 was unreachable in any sane pose.
  # Slightly below home, like T1 (0.62 target vs 0.666 home).
  "penalty_base_height": RewardTermCfg(
    func=base_height_penalty,
    weight=-25.0,
    params={"target_height": 0.96},
  ),
  "penalty_feet_ori": RewardTermCfg(
    func=foot_orientation_penalty,
    weight=-2.0,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=(FOOT_BODY_NAMES))},
  ),
  "penalty_feet_yaw_diff": RewardTermCfg(
    func=feet_yaw_diff_penalty,
    weight=-3.0,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=(FOOT_BODY_NAMES))},
  ),
  "penalty_feet_yaw_mean": RewardTermCfg(
    func=feet_yaw_mean_penalty,
    weight=-3.0,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=(FOOT_BODY_NAMES))},
  ),
  "penalty_pose_deviation": RewardTermCfg(
    func=pose_deviation_penalty,
    weight=-1.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS_PATTERNS),
      # Re-keyed from T1's weights_standing to T2's joint names. ankle_pitch/
      # ankle_roll now take T1's exact values directly (same joint type, no
      # longer merged since the serial model addresses them independently).
      # New DOF (no T1 analog) are reasoned-by-analogy placeholders, flagged
      # as first-pass: wrist_pitch ~ elbow_pitch (some natural swing
      # tolerance), wrist_yaw/wrist_roll ~ elbow_yaw (should stay centered),
      # waist_pitch/waist_roll ~ waist_yaw (T2's waist has 2 more DOF than
      # T1's yaw-only waist; no established target, same "stay near center"
      # weight as a first pass). Trailing ".*" required (unlike T1's bare
      # CamelCase names): every T2 joint name ends in "_joint", and pattern
      # resolution requires a full match, not a substring search.
      "weights_standing": {
        ".*shoulder_pitch.*": 1.0,
        ".*shoulder_roll.*": 20.0,
        ".*elbow_pitch.*": 1.0,
        ".*elbow_yaw.*": 20.0,
        ".*wrist_pitch.*": 1.0,
        ".*wrist_yaw.*": 20.0,
        ".*wrist_roll.*": 20.0,
        ".*waist_pitch.*": 3.0,
        ".*waist_roll.*": 3.0,
        ".*waist_yaw.*": 3.0,
        ".*hip_pitch.*": 0.01,
        ".*hip_roll.*": 5.0,
        ".*hip_yaw.*": 5.0,
        ".*knee_pitch.*": 0.01,
        ".*ankle_pitch.*": 5.0,
        ".*ankle_roll.*": 5.0,
      },
    },
  ),
  "penalty_action_rate": RewardTermCfg(func=action_rate_l2, weight=-1.0),
  "dof_pos_limits": RewardTermCfg(
    func=joint_pos_limits,
    weight=-1.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=NON_BALL_JOINTS_PATTERNS)
    },
  ),
  # min_dist scaled from T1's 0.15 by T2's standing-height ratio -- first-pass
  # estimate, needs empirical retuning.
  "penalty_feet_distance": RewardTermCfg(
    func=feet_distance_penalty,
    weight=-5.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=(FOOT_SITE_NAMES)),
      "min_dist": 0.21,
    },
  ),
  # site_names → linear slip; body_names → foot yaw-rate for the rotational scrub.
  "penalty_feet_slip": RewardTermCfg(
    func=feet_slip,
    weight=-2.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=(FOOT_SITE_NAMES)),
      "sensor_name": "feet_ground_contact",
      "foot_body_cfg": SceneEntityCfg("robot", body_names=(FOOT_BODY_NAMES)),
    },
  ),
  "penalty_feet_vel_z_standing": RewardTermCfg(
    func=feet_vel_z_standing,
    weight=-1.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=(FOOT_SITE_NAMES)),
      "command_name": "twist",
    },
  ),
  "penalty_dof_vel": RewardTermCfg(
    func=dof_vel_penalty,
    weight=-1e-3,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS_PATTERNS)},
  ),
  "penalty_dof_acc": RewardTermCfg(
    func=dof_acc_penalty,
    weight=-1e-6,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS_PATTERNS)},
  ),
  # Effort penalties (booster_gym weights): price torque magnitude, proximity to
  # the torque limit, and positive mechanical power. Legs only (upper body is
  # PD-held and its holding torque is not under policy control).
  "penalty_torques": RewardTermCfg(
    func=torques_penalty,
    weight=-2e-5,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS_PATTERNS)},
  ),
  "penalty_torque_tiredness": RewardTermCfg(
    func=torque_tiredness_penalty,
    weight=-1e-3,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_PATTERNS),
      "effort_limits": LEG_EFFORT_LIMITS,
    },
  ),
  "penalty_power": RewardTermCfg(
    func=power_penalty,
    weight=-2e-5,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS_PATTERNS)},
  ),
}
