"""Small tensor math helpers used across Colosseum."""

from __future__ import annotations

import torch


def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by the inverse of unit quaternions in ``(w, x, y, z)`` order.

    ``quat`` and ``vec`` may have any leading dimensions, which must contain the
    same number of elements. The returned tensor has the shape of ``vec``.
    """
    shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)
    xyz = quat[:, 1:]
    t = torch.cross(xyz, vec, dim=-1) * 2
    return (vec - quat[:, 0:1] * t + torch.cross(xyz, t, dim=-1)).view(shape)


def interp(x: torch.Tensor, table: tuple[tuple[float, float], ...]) -> torch.Tensor:
  """Piecewise-linear y(x) through the (x, y) points of ``table`` (x increasing),
  held constant beyond its ends."""
  xs = torch.tensor([p[0] for p in table], device=x.device, dtype=x.dtype)
  ys = torch.tensor([p[1] for p in table], device=x.device, dtype=x.dtype)
  x = x.clamp(xs[0], xs[-1])
  i = torch.searchsorted(xs, x.contiguous(), right=True).clamp(1, len(xs) - 1)
  return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
