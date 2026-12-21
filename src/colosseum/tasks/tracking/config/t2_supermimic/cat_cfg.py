"""Commands, actions, and terminations for t2-tracking-supermimic."""

from __future__ import annotations

from typing import Literal

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.terminations import nan_detection, time_out
from mjlab.managers import CommandTermCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking.mdp import (
  bad_anchor_ori,
  bad_anchor_pos_z_only,
)

from colosseum.robots.t2.constants import BASE_BODY_NAME
from colosseum.tasks.tracking.mdp import motion_end
from colosseum.tasks.tracking.mdp.commands import OffReferenceMotionCommandCfg

from ..t2.cat_cfg import ACTION_SCALE, TRACKED_BODY_NAMES, VELOCITY_RANGE

# Share of resets that start between the reference and the default pose: the robot's
# handover from locomotion is ~3.5 deg from the default pose, up to 49 deg from salsa's
# first frame, and a run with all resets on the reference stalled there for ~2 s.
DEFAULT_POSE_SHARE = 0.3

ACTUATED_JOINT_PATTERNS: tuple[str, ...] = (
  "^(?!aa_head_yaw_joint$|head_pitch_joint$|.*_wrist_.*).*$",
)


def commands(
  motion_file: str | list[str],
  play: bool = False,
  sampling_mode: Literal["adaptive", "uniform", "start", "external"] | None = None,
) -> dict[str, CommandTermCfg]:
  mode = sampling_mode or ("start" if play else "external")
  return {
    "motion": OffReferenceMotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=play,
      motion_file=motion_file,
      anchor_body_name=BASE_BODY_NAME,
      body_names=TRACKED_BODY_NAMES,
      sampling_mode=mode,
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
      default_pose_share=0.0 if play else DEFAULT_POSE_SHARE,
    )
  }


def actions() -> dict[str, ActionTermCfg]:
  """23 actuated body joints (head and wrists held at home)."""
  return {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=ACTUATED_JOINT_PATTERNS,
      scale=ACTION_SCALE,
      use_default_offset=True,
    )
  }


terminations: dict[str, TerminationTermCfg] = {
  "time_out": TerminationTermCfg(func=time_out, time_out=True),
  "motion_end": TerminationTermCfg(
    func=motion_end, time_out=True, params={"command_name": "motion"}
  ),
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
  "nan": TerminationTermCfg(func=nan_detection),
}
