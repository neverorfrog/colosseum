"""Actuator parameters shared by colosseum's robots.

Booster's motor model (github.com/BoosterRobotics/booster_train, assets/robots/actuator.py) gives full
torque tau up to a knee speed v_knee, then a straight line to zero at v_max. mjlab's
DcMotorActuator draws a straight line from saturation_effort at rest to zero at
velocity_limit, capped at effort_limit; saturation_effort = tau * v_max / (v_max - v_knee)
puts Booster's knee point (v_knee, tau) on that line.

BoosterMotorActuator applies that envelope to |velocity|, as Booster does, so braking
torque shrinks with speed too (DcMotorActuator keeps the full effort_limit for braking).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator
from mjlab.actuator.pd_actuator import pd_torque


@dataclass(frozen=True)
class ActuatorParameters:
  stiffness: float  # Nm/rad
  damping: float  # Nm*s/rad, as the simulated joint feels it
  effort_limit: float  # Nm
  saturation_effort: float  # Nm, torque-speed line at zero speed
  velocity_limit: float  # rad/s, torque-speed line at zero torque
  armature: float  # kg*m^2
  deploy_damping: float | None = None  # Nm*s/rad sent to the robot; None: same as damping
  frictionloss: float = 0.05  # Nm, not measured


class BoosterMotorActuator(DcMotorActuator):
  @staticmethod
  def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
    torque = pd_torque(params["stiffness"], params["damping"], cmd)
    limit = params["saturation_effort"] * (1.0 - cmd.vel.abs() / params["velocity_limit_motor"])
    limit = torch.minimum(limit.clamp(min=0.0), params["force_limit"])
    return torch.clamp(torque, -limit, limit)


# mjlab gives actuators of one exact type and delay config one lag per env, so each
# delay group needs its own type.
_DELAY_GROUP_TYPES: dict[str, type[BoosterMotorActuator]] = {}


def _delay_group_type(group: str) -> type[BoosterMotorActuator]:
  return _DELAY_GROUP_TYPES.setdefault(
    group, type(f"BoosterMotorActuator_{group}", (BoosterMotorActuator,), {})
  )


@dataclass(kw_only=True)
class BoosterMotorActuatorCfg(DcMotorActuatorCfg):
  delay_group: str
  deploy_damping: float | None = None

  def build(self, entity, target_ids, target_names) -> BoosterMotorActuator:
    return _delay_group_type(self.delay_group)(self, entity, target_ids, target_names)


def booster_motor_actuators(
  parameters: dict[str, ActuatorParameters],
  delay_groups: dict[str, str],
  delay_min_lag: int,
  delay_max_lag: int,
) -> tuple[BoosterMotorActuatorCfg, ...]:
  """One BoosterMotorActuatorCfg per joint. Every delay group (joint -> group) draws
  its own lag at reset and holds it for the whole episode, as booster_train."""
  return tuple(
    BoosterMotorActuatorCfg(
      target_names_expr=(joint,),
      stiffness=p.stiffness,
      damping=p.damping,
      deploy_damping=p.deploy_damping,
      saturation_effort=p.saturation_effort,
      effort_limit=p.effort_limit,
      velocity_limit=p.velocity_limit,
      armature=p.armature,
      frictionloss=p.frictionloss,
      delay_group=delay_groups[joint],
      delay_min_lag=delay_min_lag,
      delay_max_lag=delay_max_lag,
      delay_hold_prob=1.0,
    )
    for joint, p in parameters.items()
  )


def dc_motor_actuators(
  parameters: dict[str, ActuatorParameters], delay_min_lag: int, delay_max_lag: int
) -> tuple[DcMotorActuatorCfg, ...]:
  """One DcMotorActuatorCfg per joint."""
  return tuple(
    DcMotorActuatorCfg(
      target_names_expr=(joint,),
      stiffness=p.stiffness,
      damping=p.damping,
      saturation_effort=p.saturation_effort,
      effort_limit=p.effort_limit,
      velocity_limit=p.velocity_limit,
      armature=p.armature,
      frictionloss=p.frictionloss,
      delay_min_lag=delay_min_lag,
      delay_max_lag=delay_max_lag,
      delay_update_period=1500,
    )
    for joint, p in parameters.items()
  )


def action_scale(parameters: dict[str, ActuatorParameters]) -> dict[str, float]:
  """Per-joint action scale: one unit of action asks for a quarter of the joint's
  effort limit (kp * scale = 0.25 * effort_limit), as in booster_train."""
  return {joint: 0.25 * p.effort_limit / p.stiffness for joint, p in parameters.items()}
