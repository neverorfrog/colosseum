"""AMP discriminator: the "judge" that scores motion windows.

A small MLP over a flattened window of K consecutive AMP states (K = 2 is the
classic ``[s, s']`` transition). The loss and the style reward derived from its
output live in ``style.AmpStyle``; this module scores windows and holds the gradient
penalties.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import autograd


class AMPDiscriminator(nn.Module):
  def __init__(
    self,
    input_dim: int,
    hidden_layer_sizes: list[int],
    device: torch.device | str,
  ) -> None:
    """
    Args:
      input_dim: ``K * amp_obs_dim`` (a flattened window of K AMP states).
      hidden_layer_sizes: discriminator trunk widths, e.g. ``[512, 512]``.
    """
    super().__init__()
    self.device = torch.device(device)
    self.input_dim = input_dim

    layers: list[nn.Module] = []
    curr = input_dim
    for h in hidden_layer_sizes:
      layers.append(nn.Linear(curr, h))
      layers.append(nn.ReLU())
      curr = h
    self.trunk = nn.Sequential(*layers).to(self.device)
    self.amp_linear = nn.Linear(hidden_layer_sizes[-1], 1).to(self.device)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.amp_linear(self.trunk(x))

  def _grad_for_penalty(self, x: torch.Tensor) -> torch.Tensor:
    return autograd.grad(
      outputs=self(x).sum(), inputs=x, create_graph=True, retain_graph=True
    )[0]

  def wgan_score(self, x: torch.Tensor) -> torch.Tensor:
    """Bounded critic score ``tanh(0.4 D(x))`` (soft boundary constraint)."""
    return torch.tanh(0.4 * self(x))

  def wgan_grad_pen(
    self, expert_x: torch.Tensor, policy_x: torch.Tensor, lambda_: float
  ) -> torch.Tensor:
    """WGAN-GP: ``lambda * (||grad D(x_hat)|| - 1)^2`` on expert/policy interpolates."""
    alpha = torch.rand(expert_x.shape[0], 1, device=expert_x.device)
    x_hat = (alpha * expert_x + (1.0 - alpha) * policy_x).requires_grad_(True)
    grad = self._grad_for_penalty(x_hat)
    return lambda_ * (grad.norm(2, dim=1) - 1.0).pow(2).mean()
