# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""Shared math, gencoord, tracking reward, and motion-packing utilities."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
  yaw_quat,
)


def extract_action_scale_offset(env: object) -> tuple[torch.Tensor, torch.Tensor]:
  """Extract 1-D action scale and default offset from the env's first action term."""
  unwrapped = getattr(env, "unwrapped", env)
  action_manager = unwrapped.action_manager
  action_term = action_manager.get_term(action_manager.active_terms[0])
  device = unwrapped.device
  num_actions = action_term.action_dim

  raw_scale = action_term.scale
  if isinstance(raw_scale, (int, float)):
    scale = torch.full((1, num_actions), float(raw_scale), device=device)
  else:
    scale = raw_scale.to(device).float()
    if scale.dim() > 1:
      scale = scale[0:1]
    elif scale.dim() == 1:
      scale = scale.unsqueeze(0)

  raw_offset = action_term._offset
  if raw_offset is None:
    offset = torch.zeros((1, num_actions), device=device)
  elif isinstance(raw_offset, (int, float)):
    offset = torch.full((1, num_actions), float(raw_offset), device=device)
  else:
    offset = raw_offset.to(device).float()
    if offset.dim() > 1:
      offset = offset[0:1]
    elif offset.dim() == 1:
      offset = offset.unsqueeze(0)
  return scale, offset


def small_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """``a @ b`` without TF32 rounding, fusable by ``torch.compile``."""
  return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def rotation_error_magnitude(mat1: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
  """Angular distance between two rotation matrices in radians."""
  tr = torch.sum(mat1 * mat2, dim=(-2, -1))
  cos_angle = torch.clamp((tr - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7)
  return torch.acos(cos_angle)


def quat_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
  """Quaternions (w, x, y, z) -> 6D rotation (first two columns of rotation matrix)."""
  mat = matrix_from_quat(quat)
  return mat[..., :2].flatten(-2, -1)


def unpack_obs_dims(obs: object) -> tuple[int, int]:
  """Extract ``(full_state_dim, goal_dim)`` from env observations."""
  state_obs = obs["full_state"] if hasattr(obs, "keys") else obs
  goal_obs = obs["goal"] if hasattr(obs, "keys") else obs
  return int(state_obs.shape[-1]), int(goal_obs.shape[-1])


def quat_integrate(
  quat: torch.Tensor, ang_vel: torch.Tensor, dt: float
) -> torch.Tensor:
  """Integrate wxyz quaternion by world-frame angular velocity over ``dt``."""
  omega = ang_vel * dt
  norm_sq = (omega * omega).sum(dim=-1, keepdim=True)
  norm_safe = torch.sqrt(norm_sq + 1e-8)
  half_angle = norm_safe / 2
  axis = omega / norm_safe
  delta_q = torch.cat([torch.cos(half_angle), torch.sin(half_angle) * axis], dim=-1)
  q_next = quat_mul(delta_q, quat)
  return q_next / torch.norm(q_next, dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# Generalized-coordinate helpers
# ---------------------------------------------------------------------------


def infer_num_joints_from_state_dim(state_dim: int) -> int:
  """Infer ``J`` from ``full_state`` dim ``13 + 2 * J``."""
  if state_dim < 13 or (state_dim - 13) % 2 != 0:
    raise ValueError(
      f"Invalid full-state dim {state_dim}: expected 13 + 2 * num_joints"
    )
  return (state_dim - 13) // 2


def rep_state_dim_from_num_joints(num_joints: int) -> int:
  return 10 + 2 * num_joints


def mirror_full_state(full_state: torch.Tensor, mirror_joints) -> torch.Tensor:
  """Left-right reflection (y -> -y) of a full state; quaternion wxyz. Rotations and
  angular velocities are pseudovectors: their x and z flip."""
  pos, quat, qj, lin, ang, vj = decompose_full_state(full_state)
  flip = pos.new_tensor([1.0, -1.0, 1.0])
  axial = pos.new_tensor([-1.0, 1.0, -1.0])
  quat = quat * quat.new_tensor([1.0, -1.0, 1.0, -1.0])
  return torch.cat(
    [pos * flip, quat, mirror_joints(qj), lin * flip, ang * axial, mirror_joints(vj)], -1
  )


def decompose_full_state(
  full_state: torch.Tensor,
) -> tuple[
  torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
  """Decompose ``[root_pos(3), root_quat(4), qj(J), root_lin_vel(3), root_ang_vel(3), vj(J)]``."""
  j = infer_num_joints_from_state_dim(full_state.shape[-1])
  idx_lin = 7 + j
  idx_ang = idx_lin + 3
  idx_vj = idx_ang + 3
  return (
    full_state[..., 0:3],
    full_state[..., 3:7],
    full_state[..., 7:idx_lin],
    full_state[..., idx_lin:idx_ang],
    full_state[..., idx_ang:idx_vj],
    full_state[..., idx_vj : idx_vj + j],
  )


def decompose_rep_state(
  rep_state: torch.Tensor,
) -> tuple[
  torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
  """Decompose ``[z(1), g_b(3), v_b(3), w_b(3), qj(J), vj(J)]``."""
  if rep_state.shape[-1] < 10 or (rep_state.shape[-1] - 10) % 2 != 0:
    raise ValueError(
      f"Invalid rep-state dim {rep_state.shape[-1]}: expected 10 + 2 * num_joints"
    )
  j = (rep_state.shape[-1] - 10) // 2
  idx_vj = 10 + j
  return (
    rep_state[..., 0:1],
    rep_state[..., 1:4],
    rep_state[..., 4:7],
    rep_state[..., 7:10],
    rep_state[..., 10:idx_vj],
    rep_state[..., idx_vj : idx_vj + j],
  )


def compute_gencoord_state(full_state: torch.Tensor) -> torch.Tensor:
  """Convert full rigid-body state to root-frame generalized coordinates."""
  root_pos, root_quat, qj, root_lin_vel, root_ang_vel, vj = decompose_full_state(
    full_state
  )
  z = root_pos[..., 2:3]
  world_down = torch.zeros_like(root_lin_vel)
  world_down[..., 2] = -1.0
  g_b = quat_apply_inverse(root_quat, world_down)
  v_b = quat_apply_inverse(root_quat, root_lin_vel)
  w_b = quat_apply_inverse(root_quat, root_ang_vel)
  return torch.cat([z, g_b, v_b, w_b, qj, vj], dim=-1)


# ---------------------------------------------------------------------------
# Analytic Gaussian-kernel tracking reward (matches mjlab tracking rewards)
# ---------------------------------------------------------------------------


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  aux_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Re-anchor reference bodies to the predicted root xy + yaw in ``aux_state``."""
  delta_pos = torch.cat([aux_state[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

  tgt_pos = delta_pos.unsqueeze(-2) + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  action_rate_weight: float = 0.1,
  joint_limit_weight: float = 2.0,
  ee_ids: torch.Tensor | None = None,
  ee_top_offset: float = 0.5,
  ee_weight: float = 0.0,
  ee_std: float = 0.1,
) -> torch.Tensor:
  """Gaussian-kernel tracking reward matching mjlab's tracking env rewards."""
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos, target_quat, target_lin_vel, target_ang_vel, aux_state
  )

  terms: list[tuple[torch.Tensor, float, float]] = [
    (torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1), 0.5, 0.3),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      0.5,
      0.4,
    ),
    (torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1), 1.0, 0.3),
    ((rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1), 1.0, 0.4),
    (torch.sum((pred_lin_vel - tgt_lin_vel) ** 2, dim=-1).mean(-1), 1.0, 1.0),
    (torch.sum((pred_ang_vel - tgt_ang_vel) ** 2, dim=-1).mean(-1), 1.0, 3.14),
  ]
  if ee_weight > 0.0 and ee_ids is not None:

    def points(pos: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
      top = pos[..., 0, :] + ee_top_offset * mat[..., 0, :, 2]
      return torch.cat([pos[..., ee_ids, :], top.unsqueeze(-2)], dim=-2)

    ee_err = torch.sum((points(pred_pos, pred_rot_mat) - points(tgt_pos, tgt_mat)) ** 2, -1)
    terms.append((ee_err.mean(-1), ee_weight, ee_std))
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  return dt * (
    reward - action_rate_weight * action_rate - joint_limit_weight * joint_limit
  )


# ---------------------------------------------------------------------------
# Motion clip packing (Colosseum .npz -> mjlab_research packed directory)
# ---------------------------------------------------------------------------

_ROOT_TO_BODY = (
  ("root_pos_w", "body_pos_w"),
  ("root_quat_w", "body_quat_w"),
  ("root_lin_vel_w", "body_lin_vel_w"),
  ("root_ang_vel_w", "body_ang_vel_w"),
)


def pack_motion_clips(refs: Sequence[Path | str], out_dir: Path | str) -> Path:
  """Pack Colosseum or mjlab_research ``.npz`` clips into a ``MotionLoader`` directory.

  Accepts clips storing either ``root_*_w`` or Colosseum's ``body_*_w`` (taking
  root body index 0) without mutating the source ``.npz`` files.
  """
  ref_paths = [Path(p) for p in refs]
  if not ref_paths:
    raise ValueError("pack_motion_clips requires at least one clip")

  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)

  buckets: dict[str, list[np.ndarray]] = {
    "root_pos_w": [],
    "root_quat_w": [],
    "root_lin_vel_w": [],
    "root_ang_vel_w": [],
    "joint_pos": [],
    "joint_vel": [],
  }
  lengths: list[int] = []
  names: list[str] = []
  fps: float | None = None
  joint_names: list[str] | None = None

  for path in ref_paths:
    with np.load(path, allow_pickle=False) as data:
      clip_fps = float(np.ravel(data["fps"])[0])
      if fps is None:
        fps = clip_fps
      elif abs(clip_fps - fps) > 1e-6:
        raise ValueError(f"{path}: fps {clip_fps} differs from {fps}")

      clip_joints = [str(j) for j in data["joint_names"].tolist()]
      if joint_names is None:
        joint_names = clip_joints
      elif clip_joints != joint_names:
        raise ValueError(f"{path}: joint_names mismatch against {ref_paths[0]}")

      jp = np.asarray(data["joint_pos"], dtype=np.float32)
      jv = np.asarray(data["joint_vel"], dtype=np.float32)
      if jp.shape[0] < 2:
        raise ValueError(f"{path}: clip has fewer than 2 frames ({jp.shape[0]})")

      for root_key, body_key in _ROOT_TO_BODY:
        if root_key in data.files:
          arr = np.asarray(data[root_key], dtype=np.float32)
        elif body_key in data.files:
          arr = np.asarray(data[body_key][:, 0], dtype=np.float32)
        else:
          raise ValueError(f"{path}: missing both {root_key!r} and {body_key!r}")
        buckets[root_key].append(arr)

      buckets["joint_pos"].append(jp)
      buckets["joint_vel"].append(jv)
      lengths.append(int(jp.shape[0]))
      names.append(path.stem)

  for key, arrays in buckets.items():
    np.save(out / f"{key}.npy", np.concatenate(arrays, axis=0))
  np.save(out / "motion_ends.npy", np.cumsum(lengths, dtype=np.int64))
  np.save(out / "fps.npy", np.array(fps, dtype=np.float32))
  (out / "joint_names.json").write_text(json.dumps(joint_names))
  (out / "motion_names.json").write_text(json.dumps(names))
  return out
