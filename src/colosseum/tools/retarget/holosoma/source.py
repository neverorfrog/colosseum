"""Source motions for the cascaded retargeter: calibrated 50 Hz targets of the tracked joints.

Adapted from holosoma's ``bvh_source.py``. A source is joint world positions and rotations (from
the rest orientation) plus the rest skeleton, Z up, metres. One static rotation per joint, from
limb directions in the rest pose, maps the source rotations onto the joint frames of
soma-retargeter's zero pose, which the T2 tables are written for. Source: native SoMA BVHs
(BONES-SEED).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from colosseum.tools.retarget import bvh
from colosseum.tools.retarget.holosoma import support
from colosseum.tools.retarget.holosoma.tables import tables
from colosseum.utils.motions import Clip

TARGET_FPS = 50
TARGET_NAMES = (
  "Hips", "Chest", "LeftLeg", "RightLeg", "LeftShin", "RightShin", "LeftFoot", "RightFoot",
  "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
)
ANATOMICAL_JOINTS = frozenset((*TARGET_NAMES, "LeftToeBase", "RightToeBase", "Neck1", "LeftHandMiddle1", "RightHandMiddle1"))


@dataclasses.dataclass(frozen=True)
class SourceMotion:
  names: tuple[str, ...]
  rest: np.ndarray
  """(J, 3) rest joint positions."""
  positions: np.ndarray
  """(T, J, 3) world joint positions."""
  rotations: np.ndarray
  """(T, J, 3, 3) world rotation of each joint from its rest orientation; with ``soma_frames``,
  the joint frames themselves."""
  fps: float
  soma_frames: bool = False
  """The rotations are already soma-retargeter's joint frames (a SoMA skeleton): no calibration."""


@dataclasses.dataclass(frozen=True)
class SourceTargets:
  frames: list[dict[str, list[np.ndarray]]]
  """Per 50 Hz frame: joint -> [position, quaternion wxyz]."""
  contacts: dict[str, np.ndarray]
  """Source joint -> per-frame ground contact (support.CONTACT_BODIES)."""
  positions: dict[str, np.ndarray]
  """Tracked joint -> (T, 3) source positions at 50 Hz."""


def _crop(times: np.ndarray, clip: Clip) -> np.ndarray:
  end = times[-1] + 1e-6 if clip.end_s is None else clip.end_s
  selected = (times >= clip.start_s - 1e-8) & (times < end - 1e-8)
  if selected.sum() < 2:
    raise ValueError(f"{clip.name}: crop must contain at least two frames")
  return selected


def from_soma_bvh(path: Path, clip: Clip) -> SourceMotion:
  """A native SoMA BVH. Its zero-rotation rest lays every bone along x, so the limb-direction
  calibration does not apply; its joint frames are the BVH axes, those of the T2 tables."""
  positions, _, fps, names, rest, rotations = bvh.load_bvh(path, with_rotations=True)
  keep = _crop(np.arange(len(positions)) / fps, clip)
  zup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
  # BVH-axis frames seen from the Z-up world: (Z R Z^T) Z = Z R.
  return SourceMotion(tuple(names), rest, positions[keep], rotations[keep] @ zup, fps, soma_frames=True)


def _normalized(values: np.ndarray, label: str) -> np.ndarray:
  norms = np.linalg.norm(values, axis=-1, keepdims=True)
  if np.any(norms <= 1.0e-8):
    raise ValueError(f"cannot construct anatomical frame: degenerate {label}")
  return values / norms


def _orthonormal_frames(primary, secondary_hint, fallback_hint, label: str) -> np.ndarray:
  x_axis = _normalized(primary, f"{label} primary axis")
  y_axis = secondary_hint - np.sum(secondary_hint * x_axis, axis=-1, keepdims=True) * x_axis
  degenerate = np.linalg.norm(y_axis, axis=-1) <= 1.0e-8
  if np.any(degenerate):
    fallback = fallback_hint - np.sum(fallback_hint * x_axis, axis=-1, keepdims=True) * x_axis
    y_axis[degenerate] = fallback[degenerate]
  y_axis = _normalized(y_axis, f"{label} secondary axis")
  z_axis = _normalized(np.cross(x_axis, y_axis), f"{label} tertiary axis")
  return np.stack((x_axis, np.cross(z_axis, x_axis), z_axis), axis=-1)


def anatomical_joint_frames(positions: np.ndarray, names: tuple[str, ...]) -> dict[str, np.ndarray]:
  """Per-joint frames from limb directions: x along the bone, y from the body's lateral/vertical axes."""
  index = {name: i for i, name in enumerate(names)}
  missing = sorted(ANATOMICAL_JOINTS - index.keys())
  if missing:
    raise ValueError(f"anatomical frames need joints {missing}")

  def at(name):
    return positions[:, index[name]]

  constant_x = np.broadcast_to((1.0, 0.0, 0.0), (len(positions), 3))
  constant_y = np.broadcast_to((0.0, 1.0, 0.0), (len(positions), 3))
  hips = _orthonormal_frames(at("LeftLeg") - at("RightLeg"), at("Chest") - at("Hips"), constant_y, "hips")
  chest = _orthonormal_frames(at("LeftArm") - at("RightArm"), at("Neck1") - at("Chest"), hips[:, :, 1], "chest")
  frames = {"Hips": hips, "Chest": chest}
  for side in ("Left", "Right"):
    s = side.lower()
    frames[f"{side}Arm"] = _orthonormal_frames(at(f"{side}ForeArm") - at(f"{side}Arm"), chest[:, :, 2], hips[:, :, 1], f"{s} upper arm")
    frames[f"{side}ForeArm"] = _orthonormal_frames(at(f"{side}Hand") - at(f"{side}ForeArm"), chest[:, :, 2], hips[:, :, 1], f"{s} forearm")
    frames[f"{side}Hand"] = _orthonormal_frames(at(f"{side}HandMiddle1") - at(f"{side}Hand"), chest[:, :, 1], chest[:, :, 2], f"{s} hand")
    frames[f"{side}Leg"] = _orthonormal_frames(at(f"{side}Shin") - at(f"{side}Leg"), hips[:, :, 2], constant_x, f"{s} upper leg")
    frames[f"{side}Shin"] = _orthonormal_frames(at(f"{side}Foot") - at(f"{side}Shin"), hips[:, :, 2], constant_x, f"{s} shin")
    frames[f"{side}Foot"] = _orthonormal_frames(at(f"{side}ToeBase") - at(f"{side}Foot"), hips[:, :, 1], hips[:, :, 0], f"{s} foot")
  return frames


def _target_times(frame_count: int, source_fps: float) -> np.ndarray:
  """The 50 Hz samples inside the source clip, from its first frame."""
  count = int(np.floor((frame_count - 1) / source_fps * TARGET_FPS + 1.0e-9)) + 1
  return np.arange(count) / TARGET_FPS


def targets(source: SourceMotion) -> SourceTargets:
  """Calibrated 50 Hz position/orientation targets of the tracked joints, and the source contacts."""
  t = tables()
  rest_frames = None if source.soma_frames else anatomical_joint_frames(source.rest[None], source.names)
  index = {name: i for i, name in enumerate(source.names)}
  source_times = np.arange(len(source.positions)) / source.fps
  times = _target_times(len(source.positions), source.fps)
  resampled = {}
  for name in TARGET_NAMES:
    j = index[name]
    flat = source.positions[:, j]
    positions = np.stack([np.interp(times, source_times, flat[:, k]) for k in range(3)], axis=1)
    calibrated = source.rotations[:, j]
    if rest_frames is not None:
      calibrated = calibrated @ (rest_frames[name][0] @ t.zero_pose_frame_offsets[name])
    orientations = Slerp(source_times, Rotation.from_matrix(calibrated))(times).as_quat()[:, (3, 0, 1, 2)]
    resampled[name] = (positions, orientations)
  frames = [{name: [p[f], q[f]] for name, (p, q) in resampled.items()} for f in range(len(times))]
  positions = {name: p for name, (p, _) in resampled.items()}
  contacts = support.source_contacts({name: positions[name] for name in support.CONTACT_BODIES}, TARGET_FPS)
  return SourceTargets(frames, contacts, positions)
