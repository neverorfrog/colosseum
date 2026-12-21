"""Algorithm extensions: objects PPO calls at fixed points of its loop.

The pattern of rsl_rl's ``extensions`` (RND, Symmetry), except that PPO calls every
registered extension instead of naming each one, so PPO never knows which exist.
An AMP style reward is one (``amp/style.py``).
"""

from __future__ import annotations

from typing import Any

import torch


class AlgorithmExtension:
  """No-op base; override what the extension needs."""

  reward_group: str | None = None
  """Name of the extension's own critic group (multi-critic), whose column
  ``process_env_step`` returns; None for none."""

  def process_env_step(
    self,
    prev_obs: dict[str, torch.Tensor],
    obs: dict[str, torch.Tensor],
    rewards: torch.Tensor,
    dones: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """After ``env.step``: the (possibly reshaped) ``(N,)`` reward, and an ``(N,)``
    reward column of the extension's own critic group (None if it has none)."""
    return rewards, None

  def update(self) -> dict[str, float]:
    """After the PPO update: train the extension's own networks; metrics to log."""
    return {}

  def state_dict(self) -> dict[str, Any]:
    """Checkpoint entries, merged into the algorithm's checkpoint."""
    return {}

  def load_state_dict(self, checkpoint: dict[str, Any]) -> None:
    pass
