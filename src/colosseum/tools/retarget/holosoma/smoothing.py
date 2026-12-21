"""Causal One-Euro smoothing of retargeted joints (holosoma's ``smoothing.py``).

Per-frame IK leaves a low-amplitude tremor; the One-Euro filter (Casiez, Roussel and Vogel, CHI
2012) is a first-order low-pass whose cutoff rises with the signal's speed, so it removes the
tremor on slow joints without lagging fast motion. Frame 0 passes through unchanged.
"""

from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff_hz, dt: float):
  tau = 1.0 / (2.0 * math.pi * cutoff_hz)
  return 1.0 / (1.0 + tau / dt)


def one_euro_filter(signal: np.ndarray, *, fps: float, mincutoff_hz: float, beta: float, dcutoff_hz: float = 1.0) -> np.ndarray:
  """Filter each column of a ``(T, D)`` trajectory."""
  values = np.asarray(signal, dtype=np.float64)
  if values.shape[0] <= 1:
    return values.copy()
  dt = 1.0 / float(fps)
  alpha_derivative = _alpha(dcutoff_hz, dt)
  out = np.empty_like(values)
  out[0] = values[0]
  previous = values[0].copy()
  previous_derivative = np.zeros(values.shape[1])
  for frame in range(1, values.shape[0]):
    derivative = (values[frame] - previous) * fps
    derivative = alpha_derivative * derivative + (1.0 - alpha_derivative) * previous_derivative
    alpha = _alpha(mincutoff_hz + beta * np.abs(derivative), dt)
    out[frame] = alpha * values[frame] + (1.0 - alpha) * previous
    previous = out[frame]
    previous_derivative = derivative
  return out
