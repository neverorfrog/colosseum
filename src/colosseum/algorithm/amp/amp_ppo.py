"""AmpPPO — PPO + an Adversarial Motion Prior, mixed convexly into the task reward, or
paid as a "style" critic group of its own when reward_groups is set.

The prior is the ``AmpStyle`` extension (``amp/style.py``, where its objectives and
reward mixing are documented).
"""

from __future__ import annotations

from typing import Callable

import torch
from mjlab.envs import ManagerBasedRlEnv

from colosseum.algorithm.amp.style import AmpStyle
from colosseum.algorithm.ppo import PPO
from colosseum.config.types.algorithm import AmpPpoConfig, register_algorithm


@register_algorithm("amp_ppo", config_class=AmpPpoConfig)
class AmpPPO(PPO):
  """PPO with an AMP discriminator providing an adversarial style reward."""

  def __init__(
    self,
    config: AmpPpoConfig,
    env: ManagerBasedRlEnv,
    device: str | torch.device,
    log_fn: Callable[[dict[str, float], int], None],
    log_interval: int,
  ) -> None:
    super().__init__(
      config=config, env=env, device=device, log_fn=log_fn, log_interval=log_interval
    )
    self.style = AmpStyle(self, self.config)
    self.extensions.append(self.style)

  def _extension_reward_groups(self) -> list[str]:
    return [AmpStyle.GROUP] if self.config.reward_groups else []
