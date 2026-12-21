"""OmniRetarget settings for the T2.

Adapted from holosoma_retargeting's ``config_types`` (github.com/amazon-far/holosoma,
Apache-2.0), reduced to the T2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

TaskType = Literal["robot_only", "object_interaction", "climbing"]

ROBOT_DOF = 31
# Meshes span 1.420 m; scaled like the T1 (1.2 for 1.167 m of mesh).
ROBOT_HEIGHT = 1.46
FOOT_STICKING_LINKS = [f"{side}_foot_sphere_{i}_link" for i in range(1, 6) for side in ("left", "right")]
# Indices into the optimized vector (floating base first).
MANUAL_LB = {3: -1.0, 4: -1.0, 5: -1.0, 6: -1.0}  # quaternion
MANUAL_UB = {3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0}
# The T2 waist splits the torso: unpenalized, the IK folds there (pitch ~0.5 rad) to absorb
# leg-proportion mismatch, since only the pelvis point (9 cm above the hips) pins the
# pelvis; roll and yaw wobble too (std ~6 / ~12 deg). Penalizing them lets the shoulders
# set the pelvis, as on the rigid-torso T1.
MANUAL_COST = {23: 1.0, 24: 1.0, 25: 0.2}  # waist pitch, roll, yaw
NOMINAL_TRACKING_INDICES = np.array([], dtype=int)

SMPLH_DEMO_JOINTS = [
  "Pelvis", "L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle", "R_Toe",
  "Torso", "Spine", "Chest", "Neck", "Head", "L_Thorax", "L_Shoulder", "L_Elbow", "L_Wrist",
  "L_Index1", "L_Index2", "L_Index3", "L_Middle1", "L_Middle2", "L_Middle3", "L_Pinky1",
  "L_Pinky2", "L_Pinky3", "L_Ring1", "L_Ring2", "L_Ring3", "L_Thumb1", "L_Thumb2", "L_Thumb3",
  "R_Thorax", "R_Shoulder", "R_Elbow", "R_Wrist", "R_Index1", "R_Index2", "R_Index3",
  "R_Middle1", "R_Middle2", "R_Middle3", "R_Pinky1", "R_Pinky2", "R_Pinky3", "R_Ring1",
  "R_Ring2", "R_Ring3", "R_Thumb1", "R_Thumb2", "R_Thumb3",
]
MOCAP_DEMO_JOINTS = [
  "Hips", "Spine", "Spine1", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm",
  "LeftHand", "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3", "LeftHandIndex1",
  "LeftHandIndex2", "LeftHandIndex3", "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3",
  "LeftHandRing1", "LeftHandRing2", "LeftHandRing3", "LeftHandPinky1", "LeftHandPinky2",
  "LeftHandPinky3", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
  "RightHandThumb1", "RightHandThumb2", "RightHandThumb3", "RightHandIndex1",
  "RightHandIndex2", "RightHandIndex3", "RightHandMiddle1", "RightHandMiddle2",
  "RightHandMiddle3", "RightHandRing1", "RightHandRing2", "RightHandRing3", "RightHandPinky1",
  "RightHandPinky2", "RightHandPinky3", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
  "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "LeftFootMod", "RightFootMod",
]
SMPLX_DEMO_JOINTS = [
  "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle", "R_Ankle",
  "Spine3", "L_Foot", "R_Foot", "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder",
  "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
]

_SMPLX_T2 = {
  # Pelvis on the waist: the T2 trunk sits 0.26 m above the hips, the waist 0.09.
  "Pelvis": "waist_yaw_link",
  "L_Hip": "left_hip_pitch_link",
  "R_Hip": "right_hip_pitch_link",
  "L_Knee": "left_knee_pitch_link",
  "R_Knee": "right_knee_pitch_link",
  # Shoulder roll is 0.164 m off the midline, closer to a human shoulder than pitch (0.114).
  "L_Shoulder": "left_shoulder_roll_link",
  "R_Shoulder": "right_shoulder_roll_link",
  # Elbow yaw is the joint that bends (as the T1's Elbow_Yaw); the wrist sits 0.21 m past it.
  "L_Elbow": "left_elbow_yaw_link",
  "R_Elbow": "right_elbow_yaw_link",
  "L_Ankle": "left_ankle_pitch_link",
  "R_Ankle": "right_ankle_pitch_link",
  "L_Foot": "left_foot_sphere_5_link",
  "R_Foot": "right_foot_sphere_5_link",
  "L_Wrist": "left_wrist_yaw_link",
  "R_Wrist": "right_wrist_yaw_link",
}


@dataclass(frozen=True)
class MotionFormat:
  demo_joints: list[str]
  joints_mapping: dict[str, str]
  """Source joint -> T2 body whose origin it pins."""
  toe_names: list[str]
  default_human_height: float | None = None


FORMATS: dict[str, MotionFormat] = {
  "smplx": MotionFormat(SMPLX_DEMO_JOINTS, _SMPLX_T2, ["L_Foot", "R_Foot"]),
  # SMPL-H and MOCAP on the SMPL-X bodies (holosoma maps them only onto the G1 and T1).
  "smplh": MotionFormat(
    SMPLH_DEMO_JOINTS,
    {("L_Toe" if k == "L_Foot" else "R_Toe" if k == "R_Foot" else k): v for k, v in _SMPLX_T2.items()},
    ["L_Toe", "R_Toe"],
  ),
  "mocap": MotionFormat(
    MOCAP_DEMO_JOINTS,
    {
      "Spine1": "waist_yaw_link",
      "LeftUpLeg": "left_hip_pitch_link",
      "LeftLeg": "left_knee_pitch_link",
      "LeftToeBase": "left_foot_sphere_5_link",
      "RightUpLeg": "right_hip_pitch_link",
      "RightLeg": "right_knee_pitch_link",
      "RightToeBase": "right_foot_sphere_5_link",
      "LeftArm": "left_shoulder_roll_link",
      "LeftForeArm": "left_elbow_yaw_link",
      "LeftHandMiddle3": "left_wrist_yaw_link",
      "RightArm": "right_shoulder_roll_link",
      "RightForeArm": "right_elbow_yaw_link",
      "RightHandMiddle3": "right_wrist_yaw_link",
      "LeftFoot": "left_ankle_pitch_link",
      "RightFoot": "right_ankle_pitch_link",
    },
    ["LeftToeBase", "RightToeBase"],
    default_human_height=1.78,
  ),
}


@dataclass(frozen=True)
class FootLockConfig:
  """Explicit frame-range based foot locking constraints."""

  enable: bool = False
  windows: dict[str, list[tuple[int, int] | tuple[int, int, float]]] | None = None
  """Per-foot inclusive frame windows, (start, end) or (start, end, z_floor).
  Example: {"L_Toe": [(30, 60, 0.15)], "R_Toe": [(10, 20), (80, 95, 0.30)]}"""
  z_floor: float = 0.0
  """Floor height of the Z pinning (overridden by a per-window z)."""
  tolerance: float = 5e-3


@dataclass(frozen=True)
class SelfCollisionConfig:
  """Self-collision avoidance between body pairs."""

  enable: bool = False
  pairs: list[tuple[str, str]] = field(default_factory=list)
  """Body name pairs, e.g. [("left_elbow_yaw_link", "left_knee_pitch_link")]; empty: the
  pairs that collide in training (``retarget/qc.py``)."""
  windows: list[tuple[int, int]] | None = None
  """Inclusive frame windows where it is enforced; None: every frame."""
  tolerance: float = 0.02
  """Minimum distance (m) kept between the bodies."""


@dataclass(frozen=True)
class RetargeterConfig:
  q_a_init_idx: int = -7
  """Where the optimized variables start: -7 floating base, -3 its translation, 0 actuated
  joints."""
  activate_joint_limits: bool = True
  activate_obj_non_penetration: bool = True
  activate_foot_sticking: bool = True
  penetration_tolerance: float = 0.001
  foot_sticking_tolerance: float = 1e-3
  """Tolerance of the foot sticking constraints in x, y."""
  foot_lock: FootLockConfig = field(default_factory=FootLockConfig)
  step_size: float = 0.2
  """Trust region of each SQP iteration."""
  visualize: bool = False
  """Open a viser viewer and play the result."""
  debug: bool = False
  """Draw keypoints and the robot at every frame (needs ``visualize``)."""
  self_collision: SelfCollisionConfig = field(default_factory=SelfCollisionConfig)
  w_nominal_tracking_init: float = 5.0
  nominal_tracking_tau: float = 1e6
  """Decay of the nominal tracking weight (climbing augmentations only)."""


@dataclass(frozen=True)
class TaskConfig:
  object_name: str | None = None
  """None: "ground" (robot_only), "largebox" (object_interaction), "multi_boxes" (climbing)."""
  ground_size: int = 15
  ground_range: tuple[float, float] = (-1.0, 1.0)
  """Ground point grid of robot_only."""
  climbing_ground_size: int = 8
  climbing_ground_range: tuple[float, float] = (-2.0, 2.0)
  surface_weight_threshold: float = 0.9
  """Climbing object sampling: points above this height get ``surface_weight_high``."""
  surface_weight_high: int = 20
  surface_weight_low: int = 1
  object_dir: Path | None = None
  """Climbing scene folder; None: the sequence's own folder."""
  subject_heights: Path | None = None
  """OMOMO subject heights (``height_dict.pkl``); None: next to the data folder."""


@dataclass
class RetargetingConfig:
  """Retarget every clip of ``data_dir`` onto the T2."""

  data_dir: Path
  save_dir: Path
  task_type: TaskType = "robot_only"
  data_format: str = "smplx"
  """One of ``FORMATS``: smplx (.npz joint positions + height), smplh (InterMimic .pt),
  mocap (.npy, climbing)."""
  clips: list[str] | None = None
  """Clip names (file stems) to retarget; None: every clip in ``data_dir``."""
  augmentation: bool = False
  max_workers: int | None = None
  task_config: TaskConfig = field(default_factory=TaskConfig)
  retargeter: RetargeterConfig = field(default_factory=RetargeterConfig)
