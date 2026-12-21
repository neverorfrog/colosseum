import math
from typing import Dict

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.terminations import bad_orientation, nan_detection, time_out
from mjlab.managers import CommandTermCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from colosseum.mdp.actions import HeadPerturbActionCfg
from colosseum.tasks.locomotion.mdp.velocity_command import TrueErrorVelocityCommandCfg
from colosseum.robots.actuator import action_scale
from colosseum.robots.t1.actuators import ACTUATOR_PARAMETERS
from colosseum.tasks.locomotion.mdp.gait_phase_command import GaitPhaseCommandCfg


def commands(play: bool = False) -> Dict[str, CommandTermCfg]:
  return {
    "twist": TrueErrorVelocityCommandCfg(
      entity_name="robot",
      rel_forward_envs=0.3,
      rel_heading_envs=0.3,
      rel_standing_envs=0.1,
      heading_command=True,
      filter_weight=0.1,
      heading_control_stiffness=0.5,
      debug_vis=True,
      resampling_time_range=(5.0, 10.0),
      # stop_cycle_period=10.0,
      # stop_cycle_duration=1.0,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-1.5, 1.5),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
        heading=(-math.pi, math.pi),
      ),
    ),
    "gait_phase": GaitPhaseCommandCfg(
      gait_freq_range=(1.0, 1.5),
      gate_command_name="twist",
      gate_speed_threshold=0.05,
      randomize_phase=not play,
    ),
  }

FIXED_JOINTS = {}
UNACTUATED_JOINTS = {"AAHead_yaw", "Head_pitch"}
ACTION_SCALE: dict[str, float] = {
  name: (0.0 if name in FIXED_JOINTS else value)
  for name, value in action_scale(ACTUATOR_PARAMETERS).items()
  if name not in UNACTUATED_JOINTS
}

# Bound in RADIANS on the per-joint target deviation (raw*scale), enforced by
# ColosseumEnv.step on the raw output before anything consumes it, so the clipped
# value is what reaches the actuators, the `last_action` observation and the
# action-rate penalty alike. Faithful to B-Human/Philip's RLWalkingEngine
# (RLWalkingEngine.cpp:855): he clips the raw output to [-2, 2] with
# action_scale=1, i.e. a +/-2 rad target clamp, UNIFORM across joints. Since
# colosseum's ACTION_SCALE is per-joint, the env converts this to a per-joint raw
# bound = ACTION_CLIP_RAD / scale. At 2 rad this is a LOOSE pathology guard that
# never binds normal walking (measured swing peaks: knee ~0.97, hip ~0.84 rad),
# unlike a raw=4 clamp (knee 0.55 rad) which amputated the swing.
ACTION_CLIP_RAD = 2.0

def actions(play: bool = False) -> dict[str, ActionTermCfg]:
  return {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=("^(?!AAHead_yaw$|Head_pitch$).*$",),
      scale=ACTION_SCALE,
      use_default_offset=True,
    ),
    "head_perturb": HeadPerturbActionCfg(
      entity_name="robot",
      head_joint_names=("AAHead_yaw", "Head_pitch"),
      yaw_range=(-1.0, 1.0),
      pitch_range=(-0.2, 0.8),
      interval_range=(1.0, 3.0),
      smoothing_duration=0.3,
      enabled=not play,  # play: the head holds its home pose
    ),
  }

terminations = {
  "time_out": TerminationTermCfg(func=time_out, time_out=True),
  "fell_over": TerminationTermCfg(
    func=bad_orientation,
    params={"limit_angle": math.radians(70.0)},
  ),
  "nan": TerminationTermCfg(func=nan_detection),
}
