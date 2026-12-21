"""Commands, actions, and terminations for t2-tracking."""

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

from colosseum.mdp.actions import HeadPerturbActionCfg
from colosseum.robots.t2.constants import (
  BASE_BODY_NAME,
  FOOT_BODY_NAMES,
  HAND_BODY_NAMES,
)
from colosseum.tasks.tracking.mdp import motion_end

# The head is held at home, so its links are not tracked.
TRACKED_BODY_NAMES: tuple[str, ...] = (
  "trunk",
  "waist_yaw_link",
  "left_shoulder_pitch_link",
  "left_elbow_pitch_link",
  "left_wrist_roll_link",
  "right_shoulder_pitch_link",
  "right_elbow_pitch_link",
  "right_wrist_roll_link",
  "left_hip_roll_link",
  "left_knee_pitch_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_pitch_link",
  "right_ankle_roll_link",
)

VELOCITY_RANGE = {
  "x": (-0.5, 0.5),
  "y": (-0.5, 0.5),
  "z": (-0.2, 0.2),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}

# Booster's walk scales.
ACTION_SCALE: dict[str, float] = {
  **{f"{s}_shoulder_pitch_joint": 0.2608 for s in ("left", "right")},
  **{
    f"{s}_{j}_joint": 0.2773
    for s in ("left", "right")
    for j in ("shoulder_roll", "elbow_pitch", "elbow_yaw")
  },
  "waist_pitch_joint": 0.2212,
  "waist_roll_joint": 0.1740,
  "waist_yaw_joint": 0.3155,
  **{
    f"{s}_{j}_joint": 0.3155
    for s in ("left", "right")
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch")
  },
  **{f"{s}_ankle_pitch_joint": 0.1059 for s in ("left", "right")},
  **{f"{s}_ankle_roll_joint": 0.0950 for s in ("left", "right")},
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
  """The 23 body joints; head and wrists held at home."""
  return {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=("^(?!aa_head_yaw_joint$|head_pitch_joint$|.*_wrist_.*).*$",),
      scale=ACTION_SCALE,
      use_default_offset=True,
    ),
    "head_perturb": HeadPerturbActionCfg(
      entity_name="robot",
      head_joint_names=("aa_head_yaw_joint", "head_pitch_joint"),
      enabled=False,
    ),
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
  "ee_body_pos": TerminationTermCfg(
    func=bad_motion_body_pos_z_only,
    params={
      "command_name": "motion",
      "threshold": 0.25,
      "body_names": FOOT_BODY_NAMES + HAND_BODY_NAMES,
    },
  ),
  "nan": TerminationTermCfg(func=nan_detection),
}
