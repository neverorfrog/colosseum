# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""Return-based RSI reset sampling over motion timeline bins."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ReturnSamplerCfg:
  gamma: float = 0.99
  horizon: int = 20
  memory: int = 256
  steepness: float = 25.0
  explore: float = 0.5
  keep: float = 0.1
  fail_share: float = 0.0
  """Share of resets at ``bin_prev`` of bins where episodes recently terminated."""


class ReturnSampler:
  """Measures per-bin discounted return and focuses resets on low-return bins."""

  def __init__(
    self,
    cfg: ReturnSamplerCfg,
    bin_count: int,
    frame_count: int,
    num_envs: int,
    max_step_reward: float,
    device: str = "cpu",
    bin_prev: torch.Tensor | None = None,
  ) -> None:
    assert 0.0 < cfg.gamma < 1.0, f"gamma must be in (0, 1), got {cfg.gamma}"
    assert cfg.explore + cfg.keep < 1.0, "explore + keep must leave room for focus"
    self.cfg = cfg
    self.bin_count = bin_count
    self.frame_count = frame_count
    self.v_max = max_step_reward / (1.0 - cfg.gamma)
    self.value = torch.full((bin_count,), self.v_max, device=device)
    self.count = torch.zeros(bin_count, device=device)
    self.effort = torch.zeros(bin_count, dtype=torch.float64, device=device)
    # Termination rate of the bins where episodes end, and the bin to reset at for each.
    self.fail = torch.zeros(bin_count, device=device)
    self.bin_prev = torch.arange(bin_count, device=device) if bin_prev is None else bin_prev
    shape = (num_envs, cfg.horizon)
    self._frames = torch.zeros(shape, dtype=torch.long, device=device)
    self._rewards = torch.zeros(shape, device=device)
    self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
    self._clip_end = torch.zeros(shape, dtype=torch.bool, device=device)
    self._timed_out = torch.zeros(shape, dtype=torch.bool, device=device)
    self._step = 0

  def _bins(self, frames: torch.Tensor) -> torch.Tensor:
    return (frames * self.bin_count // self.frame_count).clamp(0, self.bin_count - 1)

  def record(
    self,
    frames: torch.Tensor,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    clip_end: torch.Tensor,
    timed_out: torch.Tensor,
  ) -> torch.Tensor | None:
    col = self._step
    self._frames[:, col] = frames
    self._rewards[:, col] = rewards
    self._terminated[:, col] = terminated
    self._clip_end[:, col] = clip_end
    self._timed_out[:, col] = timed_out
    self._step += 1
    if self._step < self.cfg.horizon:
      return None
    self._step = 0
    self._update()
    return self._distribution()

  def _dones(self) -> torch.Tensor:
    return self._terminated | self._clip_end | self._timed_out

  def _returns(self) -> torch.Tensor:
    gamma = self.cfg.gamma
    rewards = self._rewards
    next_frames = (self._frames + 1).clamp(max=self.frame_count - 1)
    next_value = torch.where(
      self._terminated,
      0.0,
      torch.where(
        self._clip_end, self.value.mean(), self.value[self._bins(next_frames)]
      ),
    )
    dones = self._dones()
    returns = torch.empty_like(rewards)
    next_return = next_value[:, -1]
    for t in reversed(range(self.cfg.horizon)):
      next_return = torch.where(dones[:, t], next_value[:, t], next_return)
      returns[:, t] = rewards[:, t] + gamma * next_return
      next_return = returns[:, t]
    return returns

  def _update(self) -> None:
    returns = self._returns()
    dones = self._dones()
    num_envs, horizon = dones.shape
    episode = torch.cumsum(dones.long(), dim=1) - dones.long()
    envs = torch.arange(num_envs, device=dones.device).unsqueeze(1)
    key = (envs * horizon + episode) * self.bin_count + self._bins(self._frames)
    keys, inverse, visits = torch.unique(
      key.reshape(-1), return_inverse=True, return_counts=True
    )
    samples = torch.zeros(keys.numel(), device=returns.device)
    samples.scatter_add_(0, inverse, returns.reshape(-1))
    samples /= visits
    bins = keys % self.bin_count
    new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
    total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
    self.count = self.count.clamp(max=self.cfg.memory) + new
    self.value = torch.where(
      new > 0, self.value + (total - new * self.value) / self.count, self.value
    )
    if self.cfg.fail_share > 0:
      ended = self._bins(self._frames)[dones]
      ones = torch.ones_like(ended, dtype=torch.float)
      n = torch.zeros_like(self.fail).scatter_add_(0, ended, ones)
      term = torch.zeros_like(self.fail).scatter_add_(
        0, ended, self._terminated[dones].float()
      )
      self.fail *= 0.999**horizon  # bins no episode ends in any more fade out
      self.fail = torch.where(
        n > 0, 0.9 * self.fail + 0.1 * term / n.clamp(min=1), self.fail
      )

  def _distribution(self) -> torch.Tensor:
    cfg = self.cfg
    focus = torch.softmax(-cfg.steepness * self.value / self.v_max, dim=0)
    self.effort += focus.double().square()
    keep = (self.effort / self.effort.sum()).float()
    explore = cfg.explore / self.bin_count
    probs = explore + (1.0 - cfg.explore - cfg.keep) * focus + cfg.keep * keep
    if cfg.fail_share > 0 and self.fail.sum() > 0:
      fail = torch.zeros_like(self.fail).index_add_(0, self.bin_prev, self.fail)
      probs = (1 - cfg.fail_share) * probs + cfg.fail_share * fail / fail.sum()
    return probs
