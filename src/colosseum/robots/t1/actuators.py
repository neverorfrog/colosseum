"""Booster T1 actuator sets.

ACTUATORS is Booster's model: effort limits, torque-speed curve and armature from
booster_train (booster_t1.py), gains from booster_deploy (github.com/BoosterRobotics).
"""

from __future__ import annotations


from colosseum.robots.actuator import ActuatorParameters, dc_motor_actuators

SIDES = ("Left", "Right")
ARM_JOINTS = ("Shoulder_Pitch", "Shoulder_Roll", "Elbow_Pitch", "Elbow_Yaw")


##
# Booster's model (default).
##

# DM4310
HEAD = ActuatorParameters(4.0, 1.0, 7.0, 7.0 * 41.89 / (41.89 - 26.18), 41.89, 0.0018)
# E4310
ARM_JOINT = ActuatorParameters(50.0, 1.0, 38.3, 38.3 * 17.59 / (17.59 - 7.85), 17.59, 0.0282528)
# E6408
WAIST = ActuatorParameters(200.0, 5.0, 68.0, 68.0 * 14.66 / (14.66 - 1.88), 14.66, 0.0478125)
HIP_ROLL_JOINT = WAIST
HIP_YAW_JOINT = WAIST
# E8112
HIP_PITCH_JOINT = ActuatorParameters(
  200.0, 5.0, 98.8, 98.8 * 15.29 / (15.29 - 7.53), 15.29, 0.0523908
)
# E8116
KNEE_JOINT = ActuatorParameters(200.0, 5.0, 130.5, 130.5 * 14.76 / (14.76 - 6.71), 14.76, 0.0636012)
# Parallel ankle on two E4315 (43 Nm, 12.15 rad/s, knee 8.38 rad/s, 0.0339552):
# pitch 1.7x effort, 0.6x speed, 2x armature; its knee point (8.38) is past its
# max speed (7.29), so full torque up to 7.29. Roll 0.4x effort, 0.6x armature.
ANKLE_PITCH_JOINT = ActuatorParameters(50.0, 2.0, 73.1, 1e3 * 73.1, 7.29, 0.0679104)
ANKLE_ROLL_JOINT = ActuatorParameters(
  50.0, 2.0, 17.2, 17.2 * 12.15 / (12.15 - 8.38), 12.15, 0.02037312
)

ACTUATOR_PARAMETERS: dict[str, ActuatorParameters] = {
  "AAHead_yaw": HEAD,
  "Head_pitch": HEAD,
  **{f"{s}_{j}": ARM_JOINT for s in SIDES for j in ARM_JOINTS},
  "Waist": WAIST,
  **{f"{s}_Hip_Pitch": HIP_PITCH_JOINT for s in SIDES},
  **{f"{s}_Hip_Roll": HIP_ROLL_JOINT for s in SIDES},
  **{f"{s}_Hip_Yaw": HIP_YAW_JOINT for s in SIDES},
  **{f"{s}_Knee_Pitch": KNEE_JOINT for s in SIDES},
  **{f"{s}_Ankle_Pitch": ANKLE_PITCH_JOINT for s in SIDES},
  **{f"{s}_Ankle_Roll": ANKLE_ROLL_JOINT for s in SIDES},
}

ACTUATORS = dc_motor_actuators(ACTUATOR_PARAMETERS, delay_min_lag=2, delay_max_lag=8)
