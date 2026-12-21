"""Shared task evaluation and optional trajectory replay."""

from copy import deepcopy


def prepare_env(source, *, duration_s: float | None = None, keep_events=None):
  """Copy a task config without training curricula or observation corruption."""
  cfg = deepcopy(source)
  cfg.curriculum = {}
  for group in cfg.observations.values():
    group.enable_corruption = False
    for term in group.terms.values():
      if hasattr(term, "delay_min_lag"):
        term.delay_min_lag = 0
        term.delay_max_lag = 0
        term.delay_update_period = 0
  if duration_s is not None:
    cfg.episode_length_s = duration_s
  if keep_events is not None:
    cfg.events = {
      name: term for name, term in cfg.events.items() if name in keep_events
    }
  return cfg
