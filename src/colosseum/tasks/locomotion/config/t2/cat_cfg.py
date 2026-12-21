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
from colosseum.robots.t2.actuators import ACTUATOR_PARAMETERS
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
      resampling_time_range=(7.0, 10.0),
      stop_cycle_period=5.0,
      stop_cycle_duration=1.5,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-1.25, 1.25),
        lin_vel_y=(-1.25, 1.25),
        ang_vel_z=(-1.1, 1.1),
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

# Wrists get action scale 0 (PD-held at HOME_QPOS): they barely affect any
# locomotion reward, so their action std was free to grow under the entropy
# bonus (2.5 at 50M in run 20260911_101258). Kept in the action space so the
# 29-DOF layout (mirror_actions, checkpoints) is unchanged.
FIXED_JOINTS = {
  f"{side}_wrist_{axis}_joint"
  for side in ("left", "right")
  for axis in ("pitch", "yaw", "roll")
} | {
  # Experiment, not a final choice: T1 has only waist yaw, T2 adds pitch/roll
  # between the torso (trunk, the IMU/root body) and the legs. Run 20260917_175744
  # showed large torso oscillation; holding these two tests whether the policy's
  # waist motion is the source. If it is, release them again and fix it with
  # gains/penalties instead.
  "waist_pitch_joint",
  "waist_roll_joint",
}
UNACTUATED_JOINTS = {"aa_head_yaw_joint", "head_pitch_joint"}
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
      actuator_names=("^(?!aa_head_yaw_joint$|head_pitch_joint$).*$",),
      scale=ACTION_SCALE,
      use_default_offset=True,
    ),
    "head_perturb": HeadPerturbActionCfg(
      entity_name="robot",
      head_joint_names=("aa_head_yaw_joint", "head_pitch_joint"),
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
