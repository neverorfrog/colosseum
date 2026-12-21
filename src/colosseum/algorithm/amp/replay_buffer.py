"""Circular buffer of POLICY AMP samples: windows of consecutive AMP states.

Distinct from the PPO rollout buffer in three ways: it holds only AMP-obs windows
(not full transitions), it feeds the discriminator (not the policy gradient), and
it persists across iterations (large, ~200k) so the discriminator sees the policy's
transitions mixed over many rollouts — which stabilizes adversarial training.

A window is ``history_steps`` frames ``[s_{t-K+1}, ..., s_t]``; K = 2 is the classic
``(state, next_state)`` transition.
"""

from __future__ import annotations

from typing import Iterator

import torch


class AMPReplayBuffer:
  def __init__(
    self,
    obs_dim: int,
    buffer_size: int,
    device: torch.device | str,
    history_steps: int = 2,
  ) -> None:
    self.device = torch.device(device)
    self.windows = torch.zeros(buffer_size, history_steps, obs_dim, device=self.device)
    self.buffer_size = buffer_size
    self.history_steps = history_steps
    self.step = 0
    self.num_samples = 0

  @staticmethod
  def _ring_put(buf: torch.Tensor, data: torch.Tensor, start: int) -> None:
    end = start + data.shape[0]
    cap = buf.shape[0]
    if end > cap:
      first = cap - start
      buf[start:] = data[:first]
      buf[: end - cap] = data[first:]
    else:
      buf[start:end] = data

  def insert_windows(self, windows: torch.Tensor) -> None:
    """Append a batch of ``(n, history_steps, obs_dim)`` windows, wrapping around."""
    n = windows.shape[0]
    self._ring_put(self.windows, windows, self.step)
    self.num_samples = min(self.buffer_size, max(self.step + n, self.num_samples))
    self.step = (self.step + n) % self.buffer_size

  def window_generator(self, num_mini_batches: int, mini_batch_size: int) -> Iterator[torch.Tensor]:
    """Random ``windows`` minibatches."""
    for _ in range(num_mini_batches):
      idx = torch.randint(0, self.num_samples, (mini_batch_size,), device=self.device)
      yield self.windows[idx]
