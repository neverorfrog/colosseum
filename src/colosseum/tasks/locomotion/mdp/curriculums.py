"""Locomotion curriculum terms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from colosseum.mdp.curriculums import global_num_envs

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers import CurriculumTermCfg


class penalty_curriculum:
  """Adaptive penalty curriculum: scale reward weights based on average episode length.

  When episodes are short (robot falls quickly) all named penalties are scaled
  down so the robot can first learn to survive. As episodes grow longer the
  scale is raised, gradually tightening the behavioural requirements.

  Scale update rule (called each time any env resets):
    - avg < level_down_threshold  →  scale *= (1 - degree)
    - avg > level_up_threshold    →  scale *= (1 + degree)
    - otherwise                   →  scale unchanged
    Scale is clamped to [min_scale, max_scale] after each update.

  The running average uses an EMA whose update weight is proportional to the
  fraction of envs that reset, making it invariant to num_envs.

  Example::

    CurriculumTermCfg(
      func=penalty_curriculum,
      params={
        "reward_names": ["body_ang_vel", "action_rate_l2", "dof_pos_limits"],
        "initial_scale":         0.1,
        "min_scale":             0.0,
        "max_scale":             1.0,
        "level_down_threshold":  150.0,   # policy steps
        "level_up_threshold":    750.0,   # policy steps
        "degree":                0.05,
      },
    )
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    self._env = env

    reward_names: list[str] = params["reward_names"]
    self._initial_scale = float(params.get("initial_scale", 0.1))
    self._min_scale = float(params.get("min_scale", 0.0))
    self._max_scale = float(params.get("max_scale", 1.0))
    self._level_down_threshold = float(params.get("level_down_threshold", 150.0))
    self._level_up_threshold = float(params.get("level_up_threshold", 750.0))
    self._degree = float(params.get("degree", 0.05))

    # Hold live references; store original weights to allow correct rescaling.
    self._original_weights: dict[str, float] = {}
    self._reward_cfgs: dict[str, Any] = {}
    for name in reward_names:
      term_cfg = env.reward_manager.get_term_cfg(name)
      self._original_weights[name] = float(term_cfg.weight)
      self._reward_cfgs[name] = term_cfg

    self._current_scale = self._initial_scale
    self._avg_episode_length = 0.0
    self._apply_scale()

  # ------------------------------------------------------------------

  def _apply_scale(self) -> None:
    for name, term_cfg in self._reward_cfgs.items():
      term_cfg.weight = self._original_weights[name] * self._current_scale

  def reset(self, env_ids: torch.Tensor) -> None:
    """Called by CurriculumManager before episode_length_buf is zeroed."""
    if env_ids is None or len(env_ids) == 0:
      return

    # Read lengths of the just-finished episodes.
    lengths = self._env.episode_length_buf[env_ids].float()
    batch_avg = float(lengths.mean().item())

    # EMA: update weight = fraction of envs that just reset (num_envs-invariant).
    alpha = min(len(env_ids) / self._env.num_envs, 1.0)
    self._avg_episode_length = self._avg_episode_length * (1.0 - alpha) + batch_avg * alpha

    if self._avg_episode_length < self._level_down_threshold:
      self._current_scale *= 1.0 - self._degree
    elif self._avg_episode_length > self._level_up_threshold:
      self._current_scale *= 1.0 + self._degree

    self._current_scale = float(
      np.clip(self._current_scale, self._min_scale, self._max_scale)
    )
    self._apply_scale()

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_names: list[str],
    **kwargs: Any,
  ) -> dict[str, torch.Tensor]:
    del env, env_ids, reward_names, kwargs
    return {
      "penalty_scale": torch.tensor(self._current_scale),
      "avg_episode_length": torch.tensor(self._avg_episode_length),
    }


class push_force_curriculum_adaptive:
  """Push force that follows what the policy survives (Kumar et al. 2017's push
  curriculum): every ``pushes_per_update`` pushes, the share that ended in a fall
  (terminated during the push or within ``window_s`` after it) moves the force
  ``step`` N up below ``low``, down above ``high``, within ``force_bounds``. Torque
  scales with force by ``torque_per_force``. Holds ``force_bounds[0]`` and resets
  push/fall counters until ``start_transitions`` transitions have elapsed. The push
  event must be ``counted_body_impulse`` (it counts pushes every step; falls are
  counted here, at resets).
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    term = env.event_manager.get_term_cfg(params["event_name"])
    self._params, self._impulse = term.params, term.func
    self._num_envs = global_num_envs(env)
    self._force = float(params["force_bounds"][0])
    self._torque_per_force = params["torque_per_force"]
    self._pushes0 = 0
    self._falls = 0
    self._rate = 0.0
    self._set()

  def _set(self) -> None:
    torque = self._force * self._torque_per_force
    self._params["force_range"] = (-self._force, self._force)
    self._params["torque_range"] = (-torque, torque)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    event_name: str,
    force_bounds: tuple[float, float],
    torque_per_force: float,
    step: float = 2.0,
    low: float = 0.05,
    high: float = 0.15,
    window_s: float = 1.0,
    pushes_per_update: int = 10_000,
    start_transitions: int = 0,
  ) -> dict[str, torch.Tensor]:
    del event_name, torque_per_force
    if env.common_step_counter * self._num_envs < start_transitions:
      self._pushes0, self._falls = self._impulse.pushes, 0
      return {
        "push_force_max": torch.tensor(self._force),
        "push_fall_rate": torch.tensor(self._rate),
      }
    if env_ids is not None and len(env_ids) > 0:
      since = env.common_step_counter - self._impulse.last_active[env_ids]
      recent = since <= round(window_s / env.step_dt)
      self._falls += int((env.termination_manager.terminated[env_ids] & recent).sum())
    pushes = self._impulse.pushes - self._pushes0
    if pushes >= pushes_per_update:
      self._rate = self._falls / pushes
      if self._rate < low:
        self._force = min(self._force + step, force_bounds[1])
      elif self._rate > high:
        self._force = max(self._force - step, force_bounds[0])
      self._set()
      self._pushes0, self._falls = self._impulse.pushes, 0
    return {
      "push_force_max": torch.tensor(self._force),
      "push_fall_rate": torch.tensor(self._rate),
    }

  def state_dict(self) -> dict[str, Any]:
    return {"force": self._force, "rate": self._rate}

  def load_state_dict(self, state: dict[str, Any]) -> None:
    self._force, self._rate = float(state["force"]), float(state["rate"])
    self._set()
