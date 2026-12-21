"""Named observation terms and one oldest-first history layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
  from mjlab.managers.observation_manager import ObservationManager


@dataclass(frozen=True)
class HistoryLayout:
  """One ordered frame layout and the number of frames supplied to ONNX."""

  terms: list[tuple[str, int]]  # (term name, dim) of ONE frame, in order
  frames: int

  def __post_init__(self):
    if self.frames <= 0 or not self.terms or any(dim <= 0 for _, dim in self.terms):
      raise ValueError("history needs positive frames and term dimensions")
    names = [name for name, _ in self.terms]
    if len(names) != len(set(names)):
      raise ValueError("history frame contains duplicate terms")

  @property
  def frame_dim(self) -> int:
    return sum(d for _, d in self.terms)

  @property
  def shape(self) -> tuple[int, int, int]:
    return (1, self.frames, self.frame_dim)

  @property
  def size(self) -> int:
    return self.frames * self.frame_dim


def term_frames_of(om: ObservationManager, group: str) -> list[int]:
  """Per-term frame count (1 = current frame only) in ``group``'s term order."""
  return [
    getattr(om.get_term_cfg(group, n), "history_length", 0) or 1
    for n in om.active_terms[group]
  ]


def frame_of(om: ObservationManager, group: str) -> tuple[list[tuple[str, int]], int]:
  """One frame's (term, dim) list and the group's max frame count (1 = no history).

  Terms inside a group may use different ``history_length`` values (e.g. a
  multi-frame proprio history paired with a 1-frame future goal window): each
  term's single-frame width divides by its own history length and ``frames`` is
  the maximum across the group.
  """
  names = om.active_terms[group]
  dims = om.group_obs_term_dim[group]
  counts = term_frames_of(om, group)
  return [(n, int(np.prod(d)) // c) for n, d, c in zip(names, dims, counts)], max(counts)


