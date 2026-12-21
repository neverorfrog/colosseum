"""Motion command whose resets can start off the reference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg


class OffReferenceMotionCommand(MotionCommand):
  cfg: OffReferenceMotionCommandCfg

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    share = self.cfg.default_pose_share
    if share <= 0.0:
      return
    ids = env_ids[torch.rand(len(env_ids), device=self.device) < share]
    if len(ids) == 0:
      return
    data = self.robot.data
    w = torch.rand(len(ids), 1, device=self.device)
    pos = torch.lerp(data.joint_pos[ids], data.default_joint_pos[ids], w)
    self.robot.write_joint_state_to_sim(pos, data.joint_vel[ids] * (1 - w), env_ids=ids)


@dataclass(kw_only=True)
class OffReferenceMotionCommandCfg(MotionCommandCfg):
  default_pose_share: float = 0.0
  """Share of resets whose joints start a uniform fraction of the way from the reference
  to the robot's default pose: where a policy that hands over (locomotion) leaves them."""

  def build(self, env) -> OffReferenceMotionCommand:
    return OffReferenceMotionCommand(self, env)
