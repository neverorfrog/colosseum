"""Prepare BVH motion as 22 SMPL-X joint positions; no SMPL fitting required."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from colosseum.tools.retarget.bvh import load_bvh
from colosseum.utils.motions import Clip

# SMPL / SMPL-X 22-body-joint kinematic tree edges for visualization.
SMPL22_PARENTS: tuple[int, ...] = (
  -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19
)

# SMPL-X body-joint order used by OmniRetarget's smplx input.
SMPLX_FROM_LAFAN = (
  "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg",
  "Spine1", "LeftFoot", "RightFoot", "Spine2", "LeftToe", "RightToe",
  "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
  "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
)


def prepare(joints, fps: float, clip: Clip, output_fps: float = 30.0):
  """Crop [start, end), filter, resample, and center without changing heading."""
  duration = len(joints) / fps
  if joints.ndim != 3 or joints.shape[1:] != (22, 3) or not np.isfinite(joints).all():
    raise ValueError(f"{clip.name}: expected finite joint positions of shape (frames, 22, 3)")
  end = duration if clip.end_s is None else clip.end_s
  if clip.start_s >= duration or end > duration + 1e-6:
    raise ValueError(f"{clip.name}: crop {clip.start_s}–{end}s exceeds source duration {duration:.6f}s")
  times = np.arange(len(joints)) / fps
  selected = (times >= clip.start_s - 1e-8) & (times < end - 1e-8)
  joints = np.asarray(joints[selected], dtype=np.float64).copy()
  if len(joints) < 2:
    raise ValueError(f"{clip.name}: crop must contain at least two frames")
  if clip.filter_cutoff_hz:
    if clip.filter_cutoff_hz >= fps / 2:
      raise ValueError(f"{clip.name}: filter cutoff must be below source Nyquist frequency")
    try:
      joints = sosfiltfilt(butter(4, clip.filter_cutoff_hz, fs=fps, output="sos"), joints, axis=0)
    except ValueError as error:
      raise ValueError(f"{clip.name}: crop too short for source filtering") from error
  old = np.arange(len(joints)) / fps
  new = np.arange(int(np.floor((len(joints) - 1) * output_fps / fps + 1e-6)) + 1) / output_fps
  flat = joints.reshape(len(joints), -1)
  joints = np.stack([np.interp(new, old, flat[:, i]) for i in range(flat.shape[1])], axis=1).reshape(-1, 22, 3)
  # OmniRetarget's initial heading uses the vector from pelvis to origin.
  left = joints[0, 1, :2] - joints[0, 2, :2]
  if np.linalg.norm(left) < 1e-6:
    raise ValueError(f"{clip.name}: degenerate hip positions")
  forward = np.array([left[1], -left[0]]) / np.linalg.norm(left)
  joints[..., :2] -= joints[0, 0, :2] + forward
  return joints.astype(np.float32)


def convert(path, clip: Clip):
  positions, parents, fps, names, rest = load_bvh(path, metadata=True)
  indices = []
  for name in SMPLX_FROM_LAFAN:
    actual = name if name in names else name.replace("Toe", "ToeBase")
    if actual not in names:
      raise ValueError(f"{path}: missing joint {name}")
    indices.append(names.index(actual))
  # BVH offsets are in each bone's local frame, so their raw Y extent is not
  # standing height. Estimate from torso and leg chain lengths instead.
  def chain_length(name):
    j, length = names.index(name), 0.0
    while parents[j] >= 0:
      parent = parents[j]
      length += np.linalg.norm(rest[j] - rest[parent])
      j = parent
    return length

  height = clip.height_m or float(chain_length("Head") +
    (chain_length("LeftFoot") + chain_length("RightFoot")) / 2 + 0.12)
  if not np.isfinite(height) or height <= 0:
    raise ValueError(f"{clip.name}: invalid estimated height; specify height_m")
  return prepare(positions[:, indices], fps, clip), height
