"""Custom termination terms for motion tracking tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def motion_end(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """True on a clip's last frame (ported from mjlab_research).

  Register with ``time_out=True`` so reaching the end of the clip ends the episode as
  a clean bootstrapped timeout instead of teleporting the robot mid-episode while
  keeping stale observation history and previous actions.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  ends = getattr(command.motion, "motion_ends", None)
  if ends is not None:
    return torch.isin(command.time_steps, ends - 1)
  return command.time_steps >= command.motion.time_step_total - 1
