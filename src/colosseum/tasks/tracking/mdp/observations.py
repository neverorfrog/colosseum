"""Custom observation terms for motion tracking tasks."""

from __future__ import annotations

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  euler_xyz_from_quat,
  matrix_from_quat,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
  yaw_quat,
)

_DEFAULT_ASSET = SceneEntityCfg("robot")


def _anchor_pos(command, frames: torch.Tensor) -> torch.Tensor:
  if hasattr(command.motion, "body_pos_w"):
    return command.motion.body_pos_w[frames, command.motion_anchor_body_index]
  if command.motion_anchor_body_index == 0:
    return command.motion.root_pos_w[frames]
  return command.motion.body_state(frames)[0][..., command.motion_anchor_body_index, :]


def _anchor_quat(command, frames: torch.Tensor) -> torch.Tensor:
  if hasattr(command.motion, "body_quat_w"):
    return command.motion.body_quat_w[frames, command.motion_anchor_body_index]
  if command.motion_anchor_body_index == 0:
    return command.motion.root_quat_w[frames]
  return command.motion.body_state(frames)[1][..., command.motion_anchor_body_index, :]


def _goal_window_indices(
  command,
  num_frames: int,
  stride: int,
) -> torch.Tensor:
  """Clamped strided future frame indices ``[t, t+stride, ..., t+(N-1)*stride]``, ``(B, N)``."""
  offsets = (
    torch.arange(num_frames, device=command.time_steps.device, dtype=command.time_steps.dtype)
    * stride
  )
  ends = getattr(command.motion, "motion_ends", None)
  if ends is not None:
    clip = torch.searchsorted(ends, command.time_steps, right=True).clamp(max=ends.numel() - 1)
    last_valid = ends[clip] - 1
    return torch.minimum(command.time_steps[:, None] + offsets[None, :], last_valid[:, None])
  total = command.motion.time_step_total - 1
  return (command.time_steps[:, None] + offsets[None, :]).clamp(0, total)


def motion_command_window(
  env,
  command_name: str = "motion",
  num_frames: int = 10,
  stride: int = 5,
) -> torch.Tensor:
  """SuperMimic-style strided future joint targets ``[q_ref, qd_ref]`` over
  ``[t, t+stride, ..., t+(num_frames-1)*stride]``, clamped to the clip end.

  Shape: ``(B, num_frames * 2 * num_joints)``. Intended for ``history_length=0``
  (current-step window only, not stacked across past observation history).
  """
  command = env.command_manager.get_term(command_name)
  idx = _goal_window_indices(command, num_frames, stride)
  frames = torch.cat(
    [command.motion.joint_pos[idx], command.motion.joint_vel[idx]], dim=-1
  )
  return frames.reshape(frames.shape[0], -1)


def motion_anchor_pos_window_b(
  env,
  command_name: str = "motion",
  num_frames: int = 10,
  stride: int = 5,
) -> torch.Tensor:
  """Future anchor positions relative to the robot's current anchor frame, ``(B, N * 3)``."""
  command = env.command_manager.get_term(command_name)
  idx = _goal_window_indices(command, num_frames, stride)
  target_pos = _anchor_pos(command, idx) + env.scene.env_origins[:, None, :]
  diff = target_pos - command.robot_anchor_pos_w[:, None, :]
  quat = command.robot_anchor_quat_w[:, None, :].expand(-1, num_frames, -1)
  return quat_apply_inverse(quat, diff).reshape(diff.shape[0], -1)


def motion_anchor_ori_window_b(
  env,
  command_name: str = "motion",
  num_frames: int = 10,
  stride: int = 5,
) -> torch.Tensor:
  """SuperMimic-style future anchor orientations (rot6d) expressed relative to the
  **robot's** current anchor over ``[t, t+stride, ..., t+(num_frames-1)*stride]``.

  Frame 0 matches ``mjlab.tasks.tracking.mdp.motion_anchor_ori_b`` identically.
  Shape: ``(B, num_frames * 6)``.
  """
  command = env.command_manager.get_term(command_name)
  idx = _goal_window_indices(command, num_frames, stride)
  target_quat = _anchor_quat(command, idx)
  yaw_offset = getattr(command, "yaw_offset_q", None)
  if yaw_offset is not None:
    target_quat = quat_mul(yaw_offset[:, None, :].expand_as(target_quat), target_quat)
  inv_robot = quat_inv(command.robot_anchor_quat_w)[:, None, :].expand_as(target_quat)
  rel_quat = quat_mul(inv_robot, target_quat)
  rot6d = matrix_from_quat(rel_quat)[..., :2].flatten(-2)  # (B, N, 6)
  return rot6d.reshape(rot6d.shape[0], -1)


def _clip(command) -> tuple[torch.Tensor, torch.Tensor]:
  """Each env's clip index and that clip's first frame."""
  ends = command.motion.motion_ends
  clip = torch.searchsorted(ends, command.time_steps, right=True).clamp(max=ends.numel() - 1)
  return clip, torch.cat([ends.new_zeros(1), ends[:-1]])[clip]


def clip_id(env, command_name: str = "motion") -> torch.Tensor:
  """The embedded export's input: the clip being tracked, ``(B, 1)``."""
  return _clip(env.command_manager.get_term(command_name))[0][:, None].float()


def clip_step(env, command_name: str = "motion") -> torch.Tensor:
  """The embedded export's input: the frame within the clip, ``(B, 1)``."""
  command = env.command_manager.get_term(command_name)
  return (command.time_steps - _clip(command)[1])[:, None].float()


def rel_rpy(env, command_name: str = "motion") -> torch.Tensor:
  """The embedded export's input: the robot anchor's roll, pitch, yaw in the frame
  where the reference anchor faces yaw 0 at the clip's start, ``(B, 3)``."""
  command = env.command_manager.get_term(command_name)
  start = _anchor_quat(command, _clip(command)[1])
  yaw_offset = getattr(command, "yaw_offset_q", None)
  if yaw_offset is not None:
    start = quat_mul(yaw_offset, start)
  quat = quat_mul(quat_inv(yaw_quat(start)), command.robot_anchor_quat_w)
  return torch.stack(euler_xyz_from_quat(quat), dim=-1)


def motion_lookahead(
  env,
  command_name: str,
  offsets: tuple[int, ...] = (10, 25, 45),
) -> torch.Tensor:
  """Reference joint positions, joint velocities, and anchor rotation (relative to the
  reference's current anchor) at future frame ``offsets`` ahead of ``time_steps``,
  clamped to the clip end."""
  command = env.command_manager.get_term(command_name)
  total = command.motion.time_step_total - 1
  inv_anchor = quat_inv(command.anchor_quat_w)
  parts = []
  for steps in offsets:
    k = (command.time_steps + steps).clamp(0, total)
    anchor = _anchor_quat(command, k)
    rot = matrix_from_quat(quat_mul(inv_anchor, anchor))
    parts.append(
      torch.cat(
        [
          command.motion.joint_pos[k],
          command.motion.joint_vel[k],
          rot[..., :2].flatten(1),
        ],
        dim=-1,
      )
    )
  return torch.cat(parts, dim=-1)


def _make_asset_obs_fn(attr_name: str, *, subtract_origins: bool = False):
  def fn(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET) -> torch.Tensor:
    val = getattr(env.scene[asset_cfg.name].data, attr_name)
    return val - env.scene.env_origins if subtract_origins else val

  return fn


root_pos_rel_origin = _make_asset_obs_fn("root_link_pos_w", subtract_origins=True)
root_quat_w = _make_asset_obs_fn("root_link_quat_w")
root_lin_vel_w = _make_asset_obs_fn("root_link_lin_vel_w")
root_ang_vel_w = _make_asset_obs_fn("root_link_ang_vel_w")
joint_pos_abs = _make_asset_obs_fn("joint_pos")
joint_vel_abs = _make_asset_obs_fn("joint_vel")
