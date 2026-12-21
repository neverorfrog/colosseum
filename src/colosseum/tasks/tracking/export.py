"""Embedded tracking export: the reference clips inside the ONNX graph.

A tracking policy reads, besides its proprioception, a goal built from the reference
clip: the joint positions and velocities of 10 future frames and the clip anchor's
orientation relative to the robot's. The embedded graph stores the clips and builds
that goal itself, so the runtime sends per step only

  clip_id    which clip (only with several clips)
  clip_step  the frame within that clip
  rel_rpy    the IMU's roll, pitch and (yaw - yaw at the clip's start)

Each clip is stored yaw-aligned (its first frame faces yaw 0), so ``rel_rpy`` puts the
robot in the clip's frame. Works for any tracking policy whose goal is t2-tracking's
two goal terms, whatever algorithm trained it.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_from_euler_xyz,
  quat_inv,
  quat_mul,
  yaw_quat,
)
from torch import nn

from colosseum.utils.observation_layout import HistoryLayout
from colosseum.tasks.tracking.config.t2.observation_cfg import (
  GOAL_NUM_FRAMES,
  GOAL_STRIDE,
)
from colosseum.utils.policy import PolicyExport

GOAL_TERMS = ("motion_command_window", "motion_anchor_ori_window_b")
EMBEDDED_TERMS = [("clip_id", 1), ("clip_step", 1), ("rel_rpy", 3)]


class EmbeddedTracker(nn.Module):
  """``policy`` (proprio history, goal in the newest frame) with the clips inside."""

  def __init__(self, policy: PolicyExport, motion, anchor_body: int):
    super().__init__()
    self.policy = policy.model
    self.frames = policy.layout.frames
    self.goal_dim = sum(d for n, d in policy.layout.terms if n in GOAL_TERMS)
    self.proprio_dim = policy.layout.frame_dim - self.goal_dim

    ends = motion.motion_ends.cpu()
    lengths = torch.diff(ends, prepend=torch.zeros(1, dtype=ends.dtype))
    starts = ends - lengths
    quat = motion.body_state(
      torch.arange(motion.time_step_total, device=motion.motion_ends.device)
    )[1]
    quat = quat[:, anchor_body].cpu()
    clip_of_frame = torch.repeat_interleave(torch.arange(len(ends)), lengths)
    yaw0 = yaw_quat(quat[starts])[clip_of_frame]
    self.register_buffer("joint_pos", motion.joint_pos.cpu().clone())
    self.register_buffer("joint_vel", motion.joint_vel.cpu().clone())
    self.register_buffer("anchor_quat", quat_mul(quat_inv(yaw0), quat))
    # int32 indices: TensorRT gathers without an int64 fallback.
    self.register_buffer("clip_start", starts.to(torch.int32))
    self.register_buffer("clip_last", (lengths - 1).to(torch.int32))
    self.register_buffer(
      "offsets", torch.arange(GOAL_NUM_FRAMES, dtype=torch.int32) * GOAL_STRIDE
    )
    self.clip_lengths = lengths.tolist()  # for the manifest
    self.cpu().eval()

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    # obs: [B, frames, proprio + (clip_id) + clip_step + rel_rpy], oldest frame first.
    bsz = obs.shape[0]
    proprio = obs[..., : self.proprio_dim]
    newest = obs[:, -1, self.proprio_dim :]
    if len(self.clip_lengths) > 1:
      clip = torch.round(newest[:, 0]).to(torch.int32).clamp(0, len(self.clip_lengths) - 1)
      newest = newest[:, 1:]
    else:
      clip = torch.zeros(bsz, dtype=torch.int32)
    step = torch.round(newest[:, 0]).to(torch.int32)
    rpy = newest[:, 1:4]

    last = self.clip_last[clip][:, None]
    window = torch.minimum(torch.clamp(step[:, None] + self.offsets, min=0), last)
    idx = self.clip_start[clip][:, None] + window  # [B, 10]
    command = torch.cat([self.joint_pos[idx], self.joint_vel[idx]], dim=-1).reshape(
      bsz, -1
    )

    robot = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
    rel = quat_mul(
      quat_inv(robot)[:, None].expand(-1, idx.shape[1], -1), self.anchor_quat[idx]
    )
    ori = matrix_from_quat(rel)[..., :2].flatten(-2).reshape(bsz, -1)

    goal = torch.cat([command, ori], dim=-1)
    pad = torch.zeros(bsz, self.frames - 1, self.goal_dim, dtype=obs.dtype)
    goal_frames = torch.cat([pad, goal[:, None]], dim=1)
    return self.policy(torch.cat([proprio, goal_frames], dim=-1))


def embedded_export(policy: PolicyExport, env) -> PolicyExport:
  """The embedded export of ``policy``, or ``policy`` itself if its goal is not the
  two goal terms (not a tracking policy)."""
  names = [n for n, _ in policy.layout.terms]
  if tuple(names[-2:]) != GOAL_TERMS:
    return policy
  command = getattr(env, "unwrapped", env).command_manager.get_term("motion")
  anchor = command.cfg.body_names.index(command.cfg.anchor_body_name)
  model = EmbeddedTracker(policy, command.motion, anchor)
  proprio = [t for t in policy.layout.terms if t[0] not in GOAL_TERMS]
  inputs = EMBEDDED_TERMS if len(model.clip_lengths) > 1 else EMBEDDED_TERMS[1:]
  layout = HistoryLayout(proprio + inputs, policy.layout.frames)
  return PolicyExport(model, layout, traced=True)
