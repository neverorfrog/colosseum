"""Booster T1: model, names, default pose and entity config."""

import mujoco

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from colosseum.robots.t1.actuators import ACTUATORS
from colosseum.robots.t1.collisions import (
  ARM_TORSO_COLLISION,
  FEET_COLLISION,
  LIMB_SELF_COLLISION,
)
from colosseum.utils import src_dir

##
# Model
##

XML = src_dir() / "robots" / "t1" / "xmls" / "t1.xml"
assert XML.exists(), f"XML not found: {XML}"


def get_spec() -> mujoco.MjSpec:
  """T1 model without actuators (added by mjlab) and without the XML's joint
  torque clamp (actuatorfrcrange): the actuator cfgs alone limit torque."""
  spec = mujoco.MjSpec.from_file(str(XML))
  spec.actuators.clear()
  for joint in spec.joints:
    joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
  return spec


##
# Names
##

# Actuated joints, in MuJoCo XML depth-first order (= arena's sim_joint_names).
JOINT_NAMES = [
  # Head
  "AAHead_yaw",
  "Head_pitch",
  # Arms
  "Left_Shoulder_Pitch",
  "Left_Shoulder_Roll",
  "Left_Elbow_Pitch",
  "Left_Elbow_Yaw",
  "Right_Shoulder_Pitch",
  "Right_Shoulder_Roll",
  "Right_Elbow_Pitch",
  "Right_Elbow_Yaw",
  # Waist
  "Waist",
  # Legs
  "Left_Hip_Pitch",
  "Left_Hip_Roll",
  "Left_Hip_Yaw",
  "Left_Knee_Pitch",
  "Left_Ankle_Pitch",
  "Left_Ankle_Roll",
  "Right_Hip_Pitch",
  "Right_Hip_Roll",
  "Right_Hip_Yaw",
  "Right_Knee_Pitch",
  "Right_Ankle_Pitch",
  "Right_Ankle_Roll",
]

BASE_BODY_NAME = "Trunk"
FOOT_BODY_NAMES = ("left_foot_link", "right_foot_link")
FOOT_SITE_NAMES = ("left_foot", "right_foot")

# Ground-contact geoms, for friction randomization and the foot_friction
# observation (one value per geom): changing this tuple breaks existing checkpoints.
FOOT_GEOM_NAMES = ("left_foot_box_collision", "right_foot_box_collision")

##
# Default pose
##

# Booster's deployed arm pose, bent-knee legs.
HOME_QPOS: dict[str, float] = {
  # Head
  "AAHead_yaw": 0.0,
  "Head_pitch": 0.0,
  # Left arm
  "Left_Shoulder_Pitch": 0.2,
  "Left_Shoulder_Roll": -1.35,
  "Left_Elbow_Pitch": 0.0,
  "Left_Elbow_Yaw": -0.5,
  # Right arm
  "Right_Shoulder_Pitch": 0.2,
  "Right_Shoulder_Roll": 1.35,
  "Right_Elbow_Pitch": 0.0,
  "Right_Elbow_Yaw": 0.5,
  # Waist
  "Waist": 0.0,
  # Left leg
  "Left_Hip_Pitch": -0.2,
  "Left_Hip_Roll": 0.0,
  "Left_Hip_Yaw": 0.0,
  "Left_Knee_Pitch": 0.4,
  "Left_Ankle_Pitch": -0.2,
  "Left_Ankle_Roll": 0.0,
  # Right leg
  "Right_Hip_Pitch": -0.2,
  "Right_Hip_Roll": 0.0,
  "Right_Hip_Yaw": 0.0,
  "Right_Knee_Pitch": 0.4,
  "Right_Ankle_Pitch": -0.2,
  "Right_Ankle_Roll": 0.0,
}

# Trunk height at reset (booster_gym: 0.72).
BASE_HEIGHT = (0.0, 0.0, 0.72)

##
# Entity
##

ARTICULATION = EntityArticulationInfoCfg(
  actuators=ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)

def get_robot_cfg(
  self_collision: bool = False,
  arm_torso_collision: bool = False,
) -> EntityCfg:
  collisions = (FEET_COLLISION,)
  if self_collision:
    collisions += (LIMB_SELF_COLLISION,)
  if arm_torso_collision:
    assert self_collision, "arm_torso_collision layers on top of self_collision"
    collisions += (ARM_TORSO_COLLISION,)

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

# Central joints map to themselves.
SYMMETRY_JOINT_NAMES: dict[str, str] = {
  "AAHead_yaw": "AAHead_yaw",
  "Head_pitch": "Head_pitch",
  "Left_Shoulder_Pitch": "Right_Shoulder_Pitch",
  "Left_Shoulder_Roll": "Right_Shoulder_Roll",
  "Left_Elbow_Pitch": "Right_Elbow_Pitch",
  "Left_Elbow_Yaw": "Right_Elbow_Yaw",
  "Right_Shoulder_Pitch": "Left_Shoulder_Pitch",
  "Right_Shoulder_Roll": "Left_Shoulder_Roll",
  "Right_Elbow_Pitch": "Left_Elbow_Pitch",
  "Right_Elbow_Yaw": "Left_Elbow_Yaw",
  "Waist": "Waist",
  "Left_Hip_Pitch": "Right_Hip_Pitch",
  "Left_Hip_Roll": "Right_Hip_Roll",
  "Left_Hip_Yaw": "Right_Hip_Yaw",
  "Left_Knee_Pitch": "Right_Knee_Pitch",
  "Left_Ankle_Pitch": "Right_Ankle_Pitch",
  "Left_Ankle_Roll": "Right_Ankle_Roll",
  "Right_Hip_Pitch": "Left_Hip_Pitch",
  "Right_Hip_Roll": "Left_Hip_Roll",
  "Right_Hip_Yaw": "Left_Hip_Yaw",
  "Right_Knee_Pitch": "Left_Knee_Pitch",
  "Right_Ankle_Pitch": "Left_Ankle_Pitch",
  "Right_Ankle_Roll": "Left_Ankle_Roll",
}

# Joints whose angle flips sign under the mirror: rotation axis x or z.
FLIP_SIGN_JOINT_NAMES: list[str] = [
  "AAHead_yaw",
  "Left_Shoulder_Roll",
  "Left_Elbow_Yaw",
  "Right_Shoulder_Roll",
  "Right_Elbow_Yaw",
  "Waist",
  "Left_Hip_Roll",
  "Left_Hip_Yaw",
  "Right_Hip_Roll",
  "Right_Hip_Yaw",
  "Left_Ankle_Roll",
  "Right_Ankle_Roll",
]
