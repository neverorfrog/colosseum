"""Booster T2: model, names, default pose and entity config."""

import mujoco

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from colosseum.robots.t2.actuators import ACTUATORS
from colosseum.robots.t2.collisions import (
  FEET_COLLISION,
  LIMB_SELF_COLLISION,
)
from colosseum.utils import src_dir

##
# Model
##

XML = src_dir() / "robots" / "t2" / "xmls" / "t2.xml"
assert XML.exists(), f"XML not found: {XML}"


def get_spec() -> mujoco.MjSpec:
  """T2 serial model (the parallel ankles and waist as plain hinges) without
  actuators (added by mjlab) and without the XML's joint torque clamp
  (actuatorfrcrange): the actuator cfgs alone limit torque."""
  spec = mujoco.MjSpec.from_file(str(XML))
  spec.actuators.clear()
  for joint in spec.joints:
    joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
  return spec


##
# Names
##

# Actuated joints, in MuJoCo XML depth-first order.
JOINT_NAMES = [
  # Head
  "aa_head_yaw_joint",
  "head_pitch_joint",
  # Left arm
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_elbow_pitch_joint",
  "left_elbow_yaw_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "left_wrist_roll_joint",
  # Right arm
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_elbow_pitch_joint",
  "right_elbow_yaw_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
  "right_wrist_roll_joint",
  # Waist
  "waist_pitch_joint",
  "waist_roll_joint",
  "waist_yaw_joint",
  # Left leg
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_pitch_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  # Right leg
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_pitch_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
]

BASE_BODY_NAME = "trunk"
FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
HAND_BODY_NAMES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
FOOT_SITE_NAMES = ("left_foot", "right_foot")

# Foot geoms for friction randomization and the foot_friction observation (one
# value per geom): changing this tuple breaks existing checkpoints.
FOOT_GEOM_NAMES = (
  "left_ankle_collision",
  "left_foot1_collision",
  "left_foot2_collision",
  "left_foot3_collision",
  "left_foot4_collision",
  "right_ankle_collision",
  "right_foot1_collision",
  "right_foot2_collision",
  "right_foot3_collision",
  "right_foot4_collision",
)

##
# Default pose
##

# Booster's deployed walk pose (T2WalkControllerCfg): straight legs and waist.
# Policies trained before Oct 12 2026 expect the old bent-knee stance.
HOME_QPOS: dict[str, float] = {
  # Head
  "aa_head_yaw_joint": 0.0,
  "head_pitch_joint": 0.0,
  # Left arm
  "left_shoulder_pitch_joint": 0.2,
  "left_shoulder_roll_joint": -1.3,
  "left_elbow_pitch_joint": 0.0,
  "left_elbow_yaw_joint": -0.5,
  "left_wrist_pitch_joint": 0.0,
  "left_wrist_yaw_joint": 0.0,
  "left_wrist_roll_joint": 0.0,
  # Right arm
  "right_shoulder_pitch_joint": 0.2,
  "right_shoulder_roll_joint": 1.3,
  "right_elbow_pitch_joint": 0.0,
  "right_elbow_yaw_joint": 0.5,
  "right_wrist_pitch_joint": 0.0,
  "right_wrist_yaw_joint": 0.0,
  "right_wrist_roll_joint": 0.0,
  # Waist
  "waist_pitch_joint": 0.0,
  "waist_roll_joint": 0.0,
  "waist_yaw_joint": 0.0,
  # Left leg
  "left_hip_pitch_joint": 0.0,
  "left_hip_roll_joint": 0.0,
  "left_hip_yaw_joint": 0.0,
  "left_knee_pitch_joint": 0.0,
  "left_ankle_pitch_joint": 0.0,
  "left_ankle_roll_joint": 0.0,
  # Right leg
  "right_hip_pitch_joint": 0.0,
  "right_hip_roll_joint": 0.0,
  "right_hip_yaw_joint": 0.0,
  "right_knee_pitch_joint": 0.0,
  "right_ankle_pitch_joint": 0.0,
  "right_ankle_roll_joint": 0.0,
}

# Trunk height with HOME_QPOS and the foot boxes on the floor; reset clearance
# lives in the reset_base event.
BASE_HEIGHT = (0.0, 0.0, 0.977)

##
# Entity
##

ARTICULATION = EntityArticulationInfoCfg(
  actuators=ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)


def get_robot_cfg(
  self_collision: bool = False,
) -> EntityCfg:
  collisions = (FEET_COLLISION,)
  if self_collision:
    collisions += (LIMB_SELF_COLLISION,)

  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=BASE_HEIGHT,
      joint_pos=HOME_QPOS,
      joint_vel={".*": 0.0},
    ),
    collisions=collisions,
    spec_fn=get_spec,
    articulation=ARTICULATION,
  )


##
# Symmetry (left-right mirror about the sagittal plane)
##

# Central joints (head, waist) map to themselves.
SYMMETRY_JOINT_NAMES: dict[str, str] = {
  "aa_head_yaw_joint": "aa_head_yaw_joint",
  "head_pitch_joint": "head_pitch_joint",
  "left_shoulder_pitch_joint": "right_shoulder_pitch_joint",
  "left_shoulder_roll_joint": "right_shoulder_roll_joint",
  "left_elbow_pitch_joint": "right_elbow_pitch_joint",
  "left_elbow_yaw_joint": "right_elbow_yaw_joint",
  "left_wrist_pitch_joint": "right_wrist_pitch_joint",
  "left_wrist_yaw_joint": "right_wrist_yaw_joint",
  "left_wrist_roll_joint": "right_wrist_roll_joint",
  "right_shoulder_pitch_joint": "left_shoulder_pitch_joint",
  "right_shoulder_roll_joint": "left_shoulder_roll_joint",
  "right_elbow_pitch_joint": "left_elbow_pitch_joint",
  "right_elbow_yaw_joint": "left_elbow_yaw_joint",
  "right_wrist_pitch_joint": "left_wrist_pitch_joint",
  "right_wrist_yaw_joint": "left_wrist_yaw_joint",
  "right_wrist_roll_joint": "left_wrist_roll_joint",
  "waist_pitch_joint": "waist_pitch_joint",
  "waist_roll_joint": "waist_roll_joint",
  "waist_yaw_joint": "waist_yaw_joint",
  "left_hip_pitch_joint": "right_hip_pitch_joint",
  "left_hip_roll_joint": "right_hip_roll_joint",
  "left_hip_yaw_joint": "right_hip_yaw_joint",
  "left_knee_pitch_joint": "right_knee_pitch_joint",
  "left_ankle_pitch_joint": "right_ankle_pitch_joint",
  "left_ankle_roll_joint": "right_ankle_roll_joint",
  "right_hip_pitch_joint": "left_hip_pitch_joint",
  "right_hip_roll_joint": "left_hip_roll_joint",
  "right_hip_yaw_joint": "left_hip_yaw_joint",
  "right_knee_pitch_joint": "left_knee_pitch_joint",
  "right_ankle_pitch_joint": "left_ankle_pitch_joint",
  "right_ankle_roll_joint": "left_ankle_roll_joint",
}

# Joints whose angle flips sign under the mirror: rotation axis x or z.
FLIP_SIGN_JOINT_NAMES: list[str] = [
  "aa_head_yaw_joint",  # axis z
  "left_shoulder_roll_joint",  # axis x
  "left_elbow_yaw_joint",  # axis z
  "left_wrist_yaw_joint",  # axis z
  "left_wrist_roll_joint",  # axis x
  "right_shoulder_roll_joint",  # axis x
  "right_elbow_yaw_joint",  # axis z
  "right_wrist_yaw_joint",  # axis z
  "right_wrist_roll_joint",  # axis x
  "waist_roll_joint",  # axis x
  "waist_yaw_joint",  # axis z
  "left_hip_roll_joint",  # axis x
  "left_hip_yaw_joint",  # axis z
  "left_ankle_roll_joint",  # axis x
  "right_hip_roll_joint",  # axis x
  "right_hip_yaw_joint",  # axis z
  "right_ankle_roll_joint",  # axis x
]
