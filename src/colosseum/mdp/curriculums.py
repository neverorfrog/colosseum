"""Colosseum-local curriculum functions."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

import torch

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers import CurriculumTermCfg


# ---------------------------------------------------------------------------
# Helpers for transition-based stage curricula
# ---------------------------------------------------------------------------

_TRANSITION_RESERVED = {"transitions", "params"}


def _validate_transition_stages(
  term_cfg: Any,
  term_name: str,
  stages: list[dict[str, Any]],
) -> None:
  """Validate ordering and field/param keys for transition-keyed stage lists."""
  for i in range(1, len(stages)):
    if stages[i]["transitions"] < stages[i - 1]["transitions"]:
      raise ValueError(
        f"Curriculum stages for '{term_name}' must be in nondecreasing "
        f"transition order, but stage {i} has transitions "
        f"{stages[i]['transitions']} < {stages[i - 1]['transitions']}."
      )
  for stage in stages:
    for key in stage:
      if key not in _TRANSITION_RESERVED and not hasattr(term_cfg, key):
        raise AttributeError(
          f"Field '{key}' does not exist on the term config for '{term_name}'."
        )
  term_params = getattr(term_cfg, "params", {})
  for stage in stages:
    unknown = stage.get("params", {}).keys() - term_params.keys()
    if unknown:
      raise KeyError(
        f"Stage at transitions={stage['transitions']} sets unknown param(s) "
        f"{unknown} on term '{term_name}'. Check for typos."
      )


def _effective_transitions(
  env: ManagerBasedRlEnv,
  num_envs: int,
  clock_attr: str | None = None,
) -> int:
  """Total agent transitions, or a curriculum CLOCK published by another term.

  ``clock_attr`` names an int attribute on the env that a gating term advances
  when it judges a stage solved (see the interceptor's
  ``interception_stage_gate``). The max keeps the clock monotone and never
  slower than real transitions, so a curriculum keyed to it degrades exactly to
  its configured schedule when no gate is present or no gate ever fires.
  """
  total = int(env.common_step_counter) * num_envs
  if clock_attr is not None:
    total = max(total, int(getattr(env, clock_attr, 0)))
  return total


def _apply_transition_stages(
  term_cfg: Any,
  total_transitions: int,
  stages: list[dict[str, Any]],
) -> dict[str, torch.Tensor]:
  """Apply all stages whose threshold has been reached; return a log snapshot."""
  for stage in stages:
    if total_transitions >= stage["transitions"]:
      for key, value in stage.items():
        if key not in _TRANSITION_RESERVED:
          setattr(term_cfg, key, value)
      if "params" in stage and hasattr(term_cfg, "params"):
        term_cfg.params.update(stage["params"])

  logged_fields: set[str] = set()
  logged_params: set[str] = set()
  for stage in stages:
    for key in stage:
      if key not in _TRANSITION_RESERVED:
        logged_fields.add(key)
    for key in stage.get("params", {}):
      logged_params.add(key)

  term_params = getattr(term_cfg, "params", {})
  result: dict[str, torch.Tensor] = {}
  for key in logged_fields:
    v = getattr(term_cfg, key)
    if isinstance(v, (int, float, bool)):
      result[key] = torch.tensor(v)
    elif isinstance(v, torch.Tensor):
      result[key] = v
  for key in logged_params:
    v = term_params[key]
    if isinstance(v, (int, float, bool)):
      result[key] = torch.tensor(v)
    elif isinstance(v, torch.Tensor):
      result[key] = v
  return result


# ---------------------------------------------------------------------------
# standing_curriculum_by_transitions
# ---------------------------------------------------------------------------


def global_num_envs(env: ManagerBasedRlEnv) -> int:
  """Envs stepped per control step across ALL ranks.

  ``env.num_envs`` is PER RANK -- train.py does not split num_envs across
  processes (see ppo.py: "num_envs is not split across ranks"), so a 2-GPU run
  launched with ``--num-envs 8192`` steps 16384 envs per control step. Every
  transition-counting curriculum below multiplies ``common_step_counter`` by
  this to get total agent transitions, so using the per-rank count made every
  stage last ``world_size`` times as many transitions as configured.
  """
  world_size = 1
  if torch.distributed.is_available() and torch.distributed.is_initialized():
    world_size = torch.distributed.get_world_size()
  else:
    try:
      world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    except ValueError:
      world_size = 1
  return int(env.num_envs) * world_size


# ---------------------------------------------------------------------------
# reward_curriculum_by_transitions
# ---------------------------------------------------------------------------


class reward_curriculum_by_transitions:
  """Schedule a reward term's fields and params over total agent transitions.

  Updates top-level ``RewardTermCfg`` fields (e.g. ``weight``) and entries in
  ``params`` by total agent transitions.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    reward_name: str = params["reward_name"]
    self._stages: list[dict[str, Any]] = params["stages"]
    self._num_envs = global_num_envs(env)
    self._term_cfg = env.reward_manager.get_term_cfg(reward_name)
    self._clock_attr: str | None = params.get("clock_attr")
    _validate_transition_stages(self._term_cfg, reward_name, self._stages)
    if self._stages:
      _apply_transition_stages(self._term_cfg, 0, self._stages)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    stages: list[dict[str, Any]],
    clock_attr: str | None = None,
  ) -> dict[str, torch.Tensor]:
    del env_ids, reward_name, stages, clock_attr
    total = _effective_transitions(env, self._num_envs, self._clock_attr)
    return _apply_transition_stages(self._term_cfg, total, self._stages)


# ---------------------------------------------------------------------------
# command_vel_curriculum  (transition-based, num_envs-invariant)
# ---------------------------------------------------------------------------


class command_vel_curriculum:
  """Transition-based velocity command range curriculum.

  Drop-in replacement for mjlab's ``commands_vel`` that uses total agent
  transitions (``common_step_counter * num_envs``) instead of raw policy
  steps, making the schedule invariant to ``num_envs``.

  Example::

    CurriculumTermCfg(
      func=command_vel_curriculum,
      params={
        "command_name": "twist",
        "velocity_stages": [
          {"transitions": 0,           "lin_vel_x": (-0.5, 0.5), "ang_vel_z": (-0.5, 0.5)},
          {"transitions": 75_000_000,  "lin_vel_x": (-1.0, 1.0), "ang_vel_z": (-0.75, 0.75)},
          {"transitions": 150_000_000, "lin_vel_x": (-2.0, 2.0), "ang_vel_z": (-1.0, 1.0)},
        ],
      },
    )
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    command_name: str = params["command_name"]
    self._stages: list[dict[str, Any]] = params["velocity_stages"]
    self._num_envs = global_num_envs(env)
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None, f"Command term '{command_name}' not found."
    self._cfg = cast(UniformVelocityCommandCfg, command_term.cfg)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    velocity_stages: list[dict[str, Any]],
  ) -> dict[str, torch.Tensor]:
    del env_ids, command_name, velocity_stages
    total = env.common_step_counter * self._num_envs
    for stage in self._stages:
      if total >= stage["transitions"]:
        if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
          self._cfg.ranges.lin_vel_x = stage["lin_vel_x"]
        if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
          self._cfg.ranges.lin_vel_y = stage["lin_vel_y"]
        if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
          self._cfg.ranges.ang_vel_z = stage["ang_vel_z"]
    return {
      "lin_vel_x_max": torch.tensor(self._cfg.ranges.lin_vel_x[1]),
      "lin_vel_y_max": torch.tensor(self._cfg.ranges.lin_vel_y[1]),
      "ang_vel_z_max": torch.tensor(self._cfg.ranges.ang_vel_z[1]),
    }


# push_force_curriculum_by_transitions
# ---------------------------------------------------------------------------


class push_force_curriculum_by_transitions:
  """Gradually increase force-based push disturbance over total agent transitions.

  Each stage specifies ``force_range`` and ``torque_range`` tuples that overwrite
  the ``apply_body_impulse`` event params directly.

  Example::

    CurriculumTermCfg(
      func=push_force_curriculum_by_transitions,
      params={
        "event_name": "push_robot",
        "stages": [
          {"transitions": 0,           "force_range": (0.0, 0.0),   "torque_range": (0.0, 0.0)},
          {"transitions": 100_000_000, "force_range": (-50.0, 50.0), "torque_range": (-5.0, 5.0)},
          {"transitions": 200_000_000, "force_range": (-100.0, 100.0), "torque_range": (-10.0, 10.0)},
        ],
      },
    )
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    event_name: str = params["event_name"]
    self._stages: list[dict[str, Any]] = params["stages"]
    self._num_envs = global_num_envs(env)
    event_term_cfg = env.event_manager.get_term_cfg(event_name)
    self._event_params: dict[str, Any] = event_term_cfg.params
    if self._stages:
      self._event_params["force_range"] = self._stages[0]["force_range"]
      self._event_params["torque_range"] = self._stages[0]["torque_range"]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    stages: list[dict[str, Any]],
  ) -> dict[str, torch.Tensor]:
    del env_ids, event_name, stages
    total = env.common_step_counter * self._num_envs
    for stage in self._stages:
      if total >= stage["transitions"]:
        self._event_params["force_range"] = stage["force_range"]
        self._event_params["torque_range"] = stage["torque_range"]
    return {
      "push_force_max": torch.tensor(float(self._event_params["force_range"][1])),
      "push_torque_max": torch.tensor(float(self._event_params["torque_range"][1])),
    }
