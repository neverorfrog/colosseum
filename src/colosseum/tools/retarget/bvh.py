"""BVH forward kinematics shared by preview and preparation."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load_bvh(path: Path, *, metadata: bool = False, with_rotations: bool = False):
  """Read BVH channels and compute joint positions in metres, Z up. ``with_rotations``
  returns (positions, parents, fps, names, rest positions, rotations) instead: each joint's
  world rotation from its rest orientation, (T, J, 3, 3), all Z up."""
  lines = path.read_text().splitlines()
  names, parents, offsets, channels = [], [], [], []
  stack = []
  pending = None
  cursor = 0
  for index, line in enumerate(lines):
    words = line.split()
    if not words:
      continue
    if words[0] == "MOTION":
      break
    if words[0] in ("ROOT", "JOINT"):
      pending = len(names)
      names.append(words[1])
      parents.append(stack[-1] if stack else -1)
      offsets.append(None)
      channels.append([])
    elif words[0] == "End":
      pending = None
    elif words[0] == "{":
      stack.append(pending)
    elif words[0] == "}":
      stack.pop()
    elif words[0] == "OFFSET" and stack[-1] is not None:
      offsets[stack[-1]] = [float(x) for x in words[1:]]
    elif words[0] == "CHANNELS":
      channels[stack[-1]] = [(name, cursor + i) for i, name in enumerate(words[2:])]
      cursor += int(words[1])
  else:
    raise ValueError(f"{path}: no MOTION section")
  count = int(lines[index + 1].split(":")[1])
  dt = float(lines[index + 2].split(":")[1])
  values = np.loadtxt(lines[index + 3:])
  if values.shape != (count, cursor) or dt <= 0:
    raise ValueError(f"{path}: invalid frame data or frame time")
  positions = np.empty((count, len(names), 3))
  rotations = []
  for j, parent in enumerate(parents):
    local = np.broadcast_to(offsets[j], (count, 3)).copy()
    rotation_channels = []
    for channel, column in channels[j]:
      if channel.endswith("position"):
        # LAFAN root translations are absolute positions (its root OFFSET
        # duplicates the first frame), matching lafan1.extract.read_bvh.
        local[:, "XYZ".index(channel[0])] = values[:, column]
      else:
        rotation_channels.append((channel[0], column))
    order = "".join(axis for axis, _ in rotation_channels)
    rotation = Rotation.from_euler(
      order, values[:, [column for _, column in rotation_channels]], degrees=True
    )
    if parent < 0:
      positions[:, j] = local
    else:
      positions[:, j] = positions[:, parent] + rotations[parent].apply(local)
      rotation = rotations[parent] * rotation
    rotations.append(rotation)
  # LAFAN uses centimetres and Y up. Preserve handedness: (x, y, z) -> (x, -z, y).
  positions = positions[:, :, [0, 2, 1]] / 100
  positions[:, :, 1] *= -1
  fps = 1 / dt
  if abs(fps - round(fps)) / fps < 1e-4:
    fps = float(round(fps))  # BVH frame times commonly round 1/30 to six decimals.
  rest = np.asarray(offsets, dtype=float).copy()
  rest[0] = 0
  for j, parent in enumerate(parents):
    if parent >= 0:
      rest[j] += rest[parent]
  if with_rotations:
    zup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    world = np.stack([r.as_matrix() for r in rotations], axis=1)
    return positions, np.asarray(parents), fps, names, rest @ zup.T / 100, zup @ world @ zup.T
  if metadata:
    return positions, np.asarray(parents), fps, names, rest / 100
  return positions, np.asarray(parents), fps

