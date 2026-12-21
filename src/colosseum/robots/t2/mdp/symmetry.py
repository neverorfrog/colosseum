"""Layer 2: T2-specific symmetry (left-right reflection about the sagittal plane).

Resolves joint mirror mapping from name-based config (SYMMETRY_JOINT_NAMES and
FLIP_SIGN_JOINT_NAMES in t2/constants.py), matching T1's convention.

Provides mirror_joints for 31-DOF joint observations and mirror_actions for the
29-DOF action space (head joints excluded).
"""

from __future__ import annotations

import torch

from colosseum.robots.t2.constants import (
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

  Works for joint positions and velocities (31-DOF, JOINT_NAMES order).

  Args:
    x: (..., 31) tensor in JOINT_NAMES order.

  Returns:
    (..., 31) mirrored tensor.
  """
  signs = _MIRROR_SIGNS.to(device=x.device)
  idx = _MIRROR_IDX.to(device=x.device)
  return x[..., idx] * signs


# Action space excludes head joints (aa_head_yaw_joint, head_pitch_joint) — 29 DOF.
_ACTION_NAMES = [
  n for n in JOINT_NAMES if n not in ("aa_head_yaw_joint", "head_pitch_joint")
]
_action_name_to_idx = {n: i for i, n in enumerate(_ACTION_NAMES)}
_ACTION_MIRROR_INDICES = [
  _action_name_to_idx[SYMMETRY_JOINT_NAMES[n]] for n in _ACTION_NAMES
]
_ACTION_MIRROR_SIGNS = [-1.0 if n in _flip_set else 1.0 for n in _ACTION_NAMES]
_MIRROR_IDX_ACTION = torch.tensor(_ACTION_MIRROR_INDICES, dtype=torch.long)
_MIRROR_SIGNS_ACTION = torch.tensor(_ACTION_MIRROR_SIGNS, dtype=torch.float32)


def mirror_actions(x: torch.Tensor) -> torch.Tensor:
  """Mirror a 29-DOF action tensor (JOINT_NAMES minus head joints).

  Args:
    x: (..., 29) action tensor in JOINT_NAMES order (head excluded).

  Returns:
    (..., 29) mirrored tensor.
  """
  signs = _MIRROR_SIGNS_ACTION.to(device=x.device)
  idx = _MIRROR_IDX_ACTION.to(device=x.device)
  return x[..., idx] * signs


# Action space without the wrists -- 23 DOF.
_ACTION_NO_WRIST_NAMES = [n for n in _ACTION_NAMES if "_wrist_" not in n]
_no_wrist_name_to_idx = {n: i for i, n in enumerate(_ACTION_NO_WRIST_NAMES)}
_MIRROR_IDX_ACTION_NO_WRISTS = torch.tensor(
  [_no_wrist_name_to_idx[SYMMETRY_JOINT_NAMES[n]] for n in _ACTION_NO_WRIST_NAMES],
  dtype=torch.long,
)
_MIRROR_SIGNS_ACTION_NO_WRISTS = torch.tensor(
  [-1.0 if n in _flip_set else 1.0 for n in _ACTION_NO_WRIST_NAMES], dtype=torch.float32
)


def mirror_actions_no_wrists(x: torch.Tensor) -> torch.Tensor:
  """Mirror a 23-DOF action tensor (JOINT_NAMES minus head and wrist joints)."""
  signs = _MIRROR_SIGNS_ACTION_NO_WRISTS.to(device=x.device)
  idx = _MIRROR_IDX_ACTION_NO_WRISTS.to(device=x.device)
  return x[..., idx] * signs
