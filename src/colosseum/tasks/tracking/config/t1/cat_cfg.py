"""Commands, actions, and terminations for t1-tracking."""

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.terminations import nan_detection, time_out
from mjlab.managers import CommandTermCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking.mdp import (
  MotionCommandCfg,
  bad_anchor_ori,
  bad_anchor_pos_z_only,
  bad_motion_body_pos_z_only,
)

from colosseum.robots.actuator import action_scale
from colosseum.robots.t1.actuators import ACTUATOR_PARAMETERS
from colosseum.robots.t1.constants import BASE_BODY_NAME, FOOT_BODY_NAMES

# Arms down to the hands: no tracking reward is joint-space, so untracked arms are
# left free (a legs-and-torso run held them still).
TRACKED_BODY_NAMES: tuple[str, ...] = (
  "Trunk",
  "Waist",
  "H1",
  "H2",
  "AL1",
  "AL3",
  "left_hand_link",
  "AR1",
  "AR3",
  "right_hand_link",
  "Hip_Roll_Left",
  "Shank_Left",
  "left_foot_link",
  "Hip_Roll_Right",
  "Shank_Right",
  "right_foot_link",
)

VELOCITY_RANGE = {
  "x": (-0.5, 0.5),
  "y": (-0.5, 0.5),
  "z": (-0.2, 0.2),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}


def commands(motion_file: str | list[str], play: bool = False) -> dict[str, CommandTermCfg]:
  return {
    "motion": MotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=True,
      motion_file=motion_file,
      anchor_body_name=BASE_BODY_NAME,
      body_names=TRACKED_BODY_NAMES,
      sampling_mode="start" if play else "adaptive",
      pose_range={}
      if play
      else {
        "x": (-0.05, 0.05),
        "y": (-0.05, 0.05),
        "z": (-0.01, 0.01),
        "roll": (-0.1, 0.1),
        "pitch": (-0.1, 0.1),
        "yaw": (-0.2, 0.2),
      },
      velocity_range={} if play else VELOCITY_RANGE,
      joint_position_range=(0.0, 0.0) if play else (-0.1, 0.1),
    )
  }


def actions() -> dict[str, ActionTermCfg]:
  return {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=action_scale(ACTUATOR_PARAMETERS),
      use_default_offset=True,
    )
  }


terminations: dict[str, TerminationTermCfg] = {
  "time_out": TerminationTermCfg(func=time_out, time_out=True),
  "anchor_pos": TerminationTermCfg(
    func=bad_anchor_pos_z_only,
    params={"command_name": "motion", "threshold": 0.25},
  ),
  "anchor_ori": TerminationTermCfg(
    func=bad_anchor_ori,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "command_name": "motion",
      "threshold": 0.8,
    },
  ),
  # The clip is a walk: a hand off the reference is no failure.
  "ee_body_pos": TerminationTermCfg(
    func=bad_motion_body_pos_z_only,
    params={
      "command_name": "motion",
      "threshold": 0.25,
      "body_names": FOOT_BODY_NAMES,
    },
  ),
  "nan": TerminationTermCfg(func=nan_detection),
}
