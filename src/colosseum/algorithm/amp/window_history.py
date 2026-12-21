"""Per-env rolling window of the last frames of an observation group (AMP)."""

from __future__ import annotations

import torch


class WindowHistory:
  """The last ``span = (steps - 1) * stride + 1`` frames per env; a window is every
  ``stride``-th of them. ``full`` is False until the current episode has ``span`` frames
  (frames from before a reset are stale and never scored)."""

  def __init__(self, steps: int, stride: int) -> None:
    assert steps >= 2 and stride >= 1, "a window needs at least 2 frames, stride >= 1"
    self.stride = stride
    self.span = (steps - 1) * stride + 1
    self.frames: torch.Tensor | None = None  # (N, span, D)
    self.length: torch.Tensor | None = None  # (N,) frames since the last reset

  def push(self, first: torch.Tensor, frame: torch.Tensor, dones: torch.Tensor) -> None:
    """Append ``frame`` (N, D); ``first`` (the pre-step frame) fills the first call."""
    if self.frames is None:
      self.frames = first.unsqueeze(1).repeat(1, self.span, 1)
      self.length = torch.ones(frame.shape[0], dtype=torch.long, device=frame.device)
    assert self.length is not None
    self.frames = torch.roll(self.frames, shifts=-1, dims=1)
    self.frames[:, -1] = frame
    self.length += 1
    self.length[dones >= 0.5] = 1

  @property
  def window(self) -> torch.Tensor:
    """(N, steps, D) frames ``stride`` apart, ending at the latest."""
    assert self.frames is not None
    return self.frames[:, :: self.stride]

  @property
  def full(self) -> torch.Tensor:
    """(N,) True where the window holds only frames of the current episode."""
    assert self.length is not None
    return self.length >= self.span
