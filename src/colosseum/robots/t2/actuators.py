"""Booster T2 actuator set (serial model: the parallel ankles and waist are plain
hinges, as in Booster's own training).

Effort limits, torque-speed curve and armature from booster_train
(booster_t2.py), gains from booster_deploy (github.com/BoosterRobotics). Motor speeds in rpm,
as Booster gives them.
"""

from __future__ import annotations

import math

from colosseum.robots.actuator import ActuatorParameters, booster_motor_actuators

_SIDES = ("left", "right")
_RPM = math.pi / 30.0

# B4522-35: 22 Nm, knee 122 rpm, max 177 rpm
HEAD_YAW = ActuatorParameters(20.0, 0.5, 22.0, 22.0 * 177 / (177 - 122), 177 * _RPM, 0.007209)
HEAD_PITCH = ActuatorParameters(30.0, 1.0, 22.0, 22.0 * 177 / (177 - 122), 177 * _RPM, 0.007209)
WRIST = ActuatorParameters(2.0, 0.1, 22.0, 22.0 * 177 / (177 - 122), 177 * _RPM, 0.007209)
# B6030-24: 74 Nm, knee 110 rpm, max 224 rpm
SHOULDER_PITCH = ActuatorParameters(
  67.1133, 2.1362, 74.0, 74.0 * 224 / (224 - 110), 224 * _RPM, 0.017
)
# B6025-24: 60 Nm, knee 123 rpm, max 227 rpm
ARM_JOINT = ActuatorParameters(54.0854, 1.7215, 60.0, 60.0 * 227 / (227 - 123), 227 * _RPM, 0.0137)
# B7629-22: 135 Nm, knee 59 rpm, max 200 rpm
WAIST_YAW = ActuatorParameters(
  110.9343, 3.5311, 135.0, 135.0 * 200 / (200 - 59), 200 * _RPM, 0.0281
)
LEG_JOINT = ActuatorParameters(
  110.9343, 3.5311, 135.0, 135.0 * 200 / (200 - 59), 200 * _RPM, 0.0281
)
# Parallel waist and ankles on B6025-24s: Booster's per-axis ratios scale effort,
# speeds and armature (waist pitch 2.3/0.5/2.884254, roll 2.4/0.4/3.825669, ankle
# pitch 2.2/0.7/2.620008, roll 1.2/1.0/0.9734019). The armature ratio is sum(j_i^2)
# with j_i = d(motor)/d(joint). The firmware applies kd on the motors, not on the
# joint (sdk_reversed t2_serial_command.cpp), so the robot gets MOTOR_KD and the
# simulated hinge feels sum(j_i^2) * MOTOR_KD; kp is applied in joint space.
MOTOR_KD = 1.7215
WAIST_PITCH = ActuatorParameters(
  155.9961, 2.884254 * MOTOR_KD, 2.3 * 60.0, 2.3 * 60.0 * 227 / (227 - 123), 0.5 * 227 * _RPM, 2.884254 * 0.0137, MOTOR_KD
)
WAIST_ROLL = ActuatorParameters(
  206.9129, 3.825669 * MOTOR_KD, 2.4 * 60.0, 2.4 * 60.0 * 227 / (227 - 123), 0.4 * 227 * _RPM, 3.825669 * 0.0137, MOTOR_KD
)
ANKLE_PITCH = ActuatorParameters(
  141.7042, 2.620008 * MOTOR_KD, 2.2 * 60.0, 2.2 * 60.0 * 227 / (227 - 123), 0.7 * 227 * _RPM, 2.620008 * 0.0137, MOTOR_KD
)
ANKLE_ROLL = ActuatorParameters(
  52.6468, 0.9734019 * MOTOR_KD, 1.2 * 60.0, 1.2 * 60.0 * 227 / (227 - 123), 1.0 * 227 * _RPM, 0.9734019 * 0.0137, MOTOR_KD
)

ACTUATOR_PARAMETERS: dict[str, ActuatorParameters] = {
  "aa_head_yaw_joint": HEAD_YAW,
  "head_pitch_joint": HEAD_PITCH,
  **{f"{s}_shoulder_pitch_joint": SHOULDER_PITCH for s in _SIDES},
  **{f"{s}_shoulder_roll_joint": ARM_JOINT for s in _SIDES},
  **{f"{s}_elbow_pitch_joint": ARM_JOINT for s in _SIDES},
  **{f"{s}_elbow_yaw_joint": ARM_JOINT for s in _SIDES},
  **{f"{s}_wrist_{a}_joint": WRIST for s in _SIDES for a in ("pitch", "yaw", "roll")},
  "waist_pitch_joint": WAIST_PITCH,
  "waist_roll_joint": WAIST_ROLL,
  "waist_yaw_joint": WAIST_YAW,
  **{f"{s}_hip_pitch_joint": LEG_JOINT for s in _SIDES},
  **{f"{s}_hip_roll_joint": LEG_JOINT for s in _SIDES},
  **{f"{s}_hip_yaw_joint": LEG_JOINT for s in _SIDES},
  **{f"{s}_knee_pitch_joint": LEG_JOINT for s in _SIDES},
  **{f"{s}_ankle_pitch_joint": ANKLE_PITCH for s in _SIDES},
  **{f"{s}_ankle_roll_joint": ANKLE_ROLL for s in _SIDES},
}



def _delay_group(joint: str) -> str:
  """booster_train's T2 actuator groups."""
  if "head" in joint:
    return "head"
  if any(k in joint for k in ("shoulder", "elbow", "wrist")):
    return "arms"
  if "waist" in joint:
    return "waist"
  return "feet" if "ankle" in joint else "legs"


# Command lag (physics steps of 5 ms) per group, fit on hardware walking logs with
# tools/sysid/latency.py (2026-11-28). Head is not fit (no action drives it).
MEASURED_LAG = {"legs": 2, "feet": 2, "arms": 3, "waist": 3, "head": 3}

# booster_train's T2 delay: 0-8 physics steps, per actuator group.
ACTUATORS = booster_motor_actuators(
  ACTUATOR_PARAMETERS,
  delay_groups={joint: _delay_group(joint) for joint in ACTUATOR_PARAMETERS},
  delay_min_lag=0,
  delay_max_lag=6,
)
