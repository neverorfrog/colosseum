"""Layer 2: T1-specific symmetry (left-right reflection about the sagittal plane).

Resolves joint mirror mapping from name-based config (SYMMETRY_JOINT_NAMES and
FLIP_SIGN_JOINT_NAMES in t1/constants.py), matching holosoma's convention.

Provides mirror_joints for 23-DOF joint observations and mirror_actions for the
21-DOF action space (head joints excluded).
"""

from __future__ import annotations

import torch

from colosseum.robots.t1.constants import (
  FLIP_SIGN_JOINT_NAMES,
  JOINT_NAMES,
  SYMMETRY_JOINT_NAMES,
)

_name_to_idx: dict[str, int] = {name: i for i, name in enumerate(JOINT_NAMES)}

# Joint permutation: index i maps to the mirrored joint's index.
JOINT_MIRROR_INDICES: list[int] = [
  _name_to_idx[SYMMETRY_JOINT_NAMES[name]] for name in JOINT_NAMES
]

# Sign mask: -1 for joints whose sign flips under mirroring, +1 otherwise.
_flip_set: set[str] = set(FLIP_SIGN_JOINT_NAMES)
JOINT_MIRROR_SIGNS: list[float] = [
  -1.0 if name in _flip_set else 1.0 for name in JOINT_NAMES
]

# Pre-built tensors so mirror_joints is allocation-free at runtime.
_MIRROR_IDX = torch.tensor(JOINT_MIRROR_INDICES, dtype=torch.long)
_MIRROR_SIGNS = torch.tensor(JOINT_MIRROR_SIGNS, dtype=torch.float32)


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
  """Mirror a joint-indexed tensor under left-right reflection.

  Works for joint positions and velocities (23-DOF, JOINT_NAMES order).

  Args:
    x: (..., 23) tensor in JOINT_NAMES order.

  Returns:
    (..., 23) mirrored tensor.
  """
  signs = _MIRROR_SIGNS.to(device=x.device)
  idx = _MIRROR_IDX.to(device=x.device)
  return x[..., idx] * signs


# Action space excludes head joints (AAHead_yaw, Head_pitch) — 21 DOF.
_ACTION_NAMES = [
  n for n in JOINT_NAMES if n not in ("AAHead_yaw", "Head_pitch")
]
_action_name_to_idx = {n: i for i, n in enumerate(_ACTION_NAMES)}
_ACTION_MIRROR_INDICES = [
  _action_name_to_idx[SYMMETRY_JOINT_NAMES[n]] for n in _ACTION_NAMES
]
_ACTION_MIRROR_SIGNS = [
  -1.0 if n in _flip_set else 1.0 for n in _ACTION_NAMES
]
_MIRROR_IDX_ACTION = torch.tensor(_ACTION_MIRROR_INDICES, dtype=torch.long)
_MIRROR_SIGNS_ACTION = torch.tensor(_ACTION_MIRROR_SIGNS, dtype=torch.float32)


def mirror_actions(x: torch.Tensor) -> torch.Tensor:
  """Mirror a 21-DOF action tensor (JOINT_NAMES minus head joints).

  Trailing columns beyond the 21 joints are passed through UNCHANGED. A task may
  append non-joint action dims after the joint block (the interceptor appends a
  scalar gait frequency), and those are scalars under left-right reflection: a
  mirrored gait runs at the same cadence. This matters because ResidualPPO reuses
  this one function for two differently-sized tensors -- the ``actions``
  OBSERVATION, which is scoped to the joint term, and the full ACTION vector fed
  to ``augment_actions``. Before any task appended a dim those were both 21 wide.

  Args:
    x: (..., 21) action tensor in JOINT_NAMES order (head excluded), or
      (..., 21 + k) with k task-specific non-joint dims appended.

  Returns:
    Tensor of the same shape, joint block mirrored, any tail left alone.
  """
  signs = _MIRROR_SIGNS_ACTION.to(device=x.device)
  idx = _MIRROR_IDX_ACTION.to(device=x.device)
  n = idx.shape[0]
  if x.shape[-1] == n:
    return x[..., idx] * signs
  if x.shape[-1] < n:
    raise ValueError(
      f"mirror_actions expects at least {n} action dims, got {x.shape[-1]}"
    )
  return torch.cat([x[..., :n][..., idx] * signs, x[..., n:]], dim=-1)


