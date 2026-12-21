"""Gait phase clock command term.

Maintains a two-foot phase vector [φ_left, φ_right] that advances at a
per-env cadence tied to the live commanded speed (faster commanded speed
-> higher step frequency, like a real gait). The policy observes
[cos(φ_L), cos(φ_R), sin(φ_L), sin(φ_R)] — 4 values that encode the
current expected stance/swing state of each foot.

Phase convention:
  - Walking: left foot starts at φ=0 (or random), right foot at φ=π (half-period
    offset from left). When ``randomize_phase=True`` the absolute offset is
    uniformly sampled from [-π, π) so the policy cannot memorise a fixed alignment.
  - Standing: both feet are snapped to φ=π every step when ‖cmd_xy‖ < threshold
    AND |ω_z| < threshold. At π the cubic Bézier profile in feet_phase evaluates
    to 0, driving both feet to the ground. The observation becomes [-1, -1, 0, 0].
  - κ = (1 + cos(φ)) / 2  ∈ [0, 1] is the smooth swing indicator
    (κ≈1 = full swing at φ≈0, κ≈0 = full stance at φ≈π); used by phase-schedule
    rewards.

Cadence depends on the instantaneous commanded speed (linear or angular,
whichever demands the higher frequency), so it is no longer constant over an
episode -- phase is accumulated per step instead of the old closed-form
``episode_length × step_dt × 2π × gait_freq``::

  speed_scale = max(lin_speed / max_speed, yaw_rate / max_yaw_rate)
  gait_freq = lerp(freq_range[0], freq_range[1], clamp(speed_scale, 0, 1))
  φ += 2π × step_dt × gait_freq

Setting ``freq_action_name`` replaces that map with a cadence the POLICY emits
(see ``gait_freq_action.py``), for tasks where the right step frequency is not a
function of commanded speed -- e.g. the interceptor, which must step faster to
close its stance against a fast ball while barely translating::

  gait_freq = lerp(freq_range[0], freq_range[1], sigmoid(a_freq))
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers import CommandTerm, CommandTermCfg

from colosseum.utils.math import interp

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class GaitPhaseCommand(CommandTerm):
  """Two-foot gait phase clock."""

  cfg: GaitPhaseCommandCfg

  def __init__(self, cfg: GaitPhaseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    N = env.num_envs
    self._phase = torch.zeros((N, 2), device=env.device)
    self._phase_offset = torch.zeros((N, 2), device=env.device)
    # Left-foot phase an event set for the coming reset (nan: none, random as usual).
    self._reset_phase = torch.full((N,), math.nan, device=env.device)
    self._gate_cmd = cfg.gate_command_name

  # ------------------------------------------------------------------
  # CommandTerm interface
  # ------------------------------------------------------------------

  @property
  def command(self) -> torch.Tensor:
    """[cos(φ_L), cos(φ_R), sin(φ_L), sin(φ_R)]. Shape (N, 4).

    Standing envs have phase snapped to π in _update_command, so they
    produce [-1, -1, 0, 0] — a stable signal the policy learns to associate
    with both feet on the ground. No gating needed here.
    """
    return torch.cat([torch.cos(self._phase), torch.sin(self._phase)], dim=-1)

  @property
  def phase(self) -> torch.Tensor:
    """Raw phase angles [φ_left, φ_right]. Shape (N, 2)."""
    return self._phase

  @property
  def swing_indicator(self) -> torch.Tensor:
    """κ = (1 + cos(φ)) / 2 ∈ [0, 1] per foot. Shape (N, 2).

    κ≈1 at φ≈0 (peak swing), κ≈0 at φ≈π (stance / standing snap).
    """
    return (1.0 + torch.cos(self._phase)) / 2.0

  def set_reset_phase(self, env_ids: torch.Tensor, phase_left: torch.Tensor) -> None:
    """Start these envs' clock at ``phase_left`` on their reset (events run before
    the command manager resets). nan entries keep the usual start."""
    self._reset_phase[env_ids] = phase_left

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    device = self._env.device

    if self.cfg.randomize_phase:
      self._phase_offset[env_ids, 0] = (
        torch.rand(n, device=device) * (2 * math.pi) - math.pi
      )
    else:
      self._phase_offset[env_ids, 0] = 0.0

    self._phase_offset[env_ids, 1] = (
      (self._phase_offset[env_ids, 0] + math.pi + math.pi)
      % (2.0 * math.pi)
      - math.pi
    )

    self._phase[env_ids] = self._phase_offset[env_ids]

    given = env_ids[~torch.isnan(self._reset_phase[env_ids])]
    left = self._reset_phase[given]
    self._phase[given] = torch.stack([left, (left + 2 * math.pi) % (2 * math.pi) - math.pi], dim=-1)
    self._reset_phase[env_ids] = math.nan

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    # ``_phase`` is integrated every control step, so the advance must be scoped:
    # on the reset path this runs for the reset envs only, and stepping the other
    # envs' phase here would desynchronise them from the gait rewards.
    idx = slice(None) if env_ids is None else env_ids
    lo, hi = self.cfg.gait_freq_range

    if self.cfg.freq_action_name is not None:
      # Policy-commanded cadence: the GaitFreqAction term's [0, 1] scalar is
      # lerped across the same freq_range the speed map would have used. The
      # standing snap below still applies, so a standing env's phase is pinned
      # to pi regardless of what cadence the policy asked for.
      term = self._env.action_manager.get_term(self.cfg.freq_action_name)
      gait_freq = lo + term.normalized * (hi - lo)
      if self._gate_cmd is not None:
        cmd = self._env.command_manager.get_command(self._gate_cmd)
        speed = torch.norm(cmd[:, :2], dim=-1)
    elif self._gate_cmd is not None:
      cmd = self._env.command_manager.get_command(self._gate_cmd)
      speed = torch.norm(cmd[:, :2], dim=-1)
      yaw_rate = torch.abs(cmd[:, 2])
      speed_scale = torch.clamp(
        torch.maximum(speed / self.cfg.max_speed, yaw_rate / self.cfg.max_yaw_rate),
        0.0,
        1.0,
      )
      gait_freq = lo + speed_scale * (hi - lo)
      if self.cfg.freq_table is not None:
        # Linear speed through the table; a turn still speeds stepping up as before.
        turn_freq = lo + torch.clamp(yaw_rate / self.cfg.max_yaw_rate, 0.0, 1.0) * (hi - lo)
        gait_freq = torch.maximum(interp(speed, self.cfg.freq_table), turn_freq)
    else:
      gait_freq = torch.full(
        (self._env.num_envs,), 0.5 * (lo + hi), device=self._env.device
      )

    phase_dt = 2.0 * math.pi * self._env.step_dt * gait_freq
    self._phase[idx, 0] = (self._phase[idx, 0] + phase_dt[idx] + math.pi) % (2.0 * math.pi) - math.pi
    # Right foot half a cycle from the left, re-derived every step: the standing snap
    # below sets both to pi, and they must not walk off in phase.
    self._phase[idx, 1] = (self._phase[idx, 0] + 2.0 * math.pi) % (2.0 * math.pi) - math.pi

    if self._gate_cmd is not None:
      thr = self.cfg.gate_speed_threshold
      moving = (speed > thr) | (torch.abs(cmd[:, 2]) > thr)
      standing = ~moving
      if standing.any():
        self._phase[standing] = math.pi

  def _update_metrics(self) -> None:
    pass

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    pass


@dataclass(kw_only=True)
class GaitPhaseCommandCfg(CommandTermCfg):
  """Configuration for GaitPhaseCommand.

  Parameters
  ----------
  gait_freq_range : tuple[float, float]
    Cadence bounds [low, high] in Hz for the speed -> frequency map: at
    ``speed=0`` the gait runs at ``low``, at ``speed>=max_speed`` at ``high``,
    linearly interpolated in between. Requires ``gate_command_name`` to know
    the current speed; falls back to a constant ``(low+high)/2`` otherwise.
    Default ``(1.25, 1.75)``.
  max_speed : float
    Commanded speed (m/s) at which cadence saturates at ``gait_freq_range[1]``.
    Default ``1.25``.
  max_yaw_rate : float
    Commanded yaw rate (rad/s) at which cadence saturates at
    ``gait_freq_range[1]``. Cadence is driven by whichever of linear speed or
    yaw rate demands the higher frequency, so a pure turn-in-place command
    still speeds up stepping. Default ``1.0``.
  randomize_phase : bool
    If True, randomise the initial phase offset at each episode reset so the
    policy learns a phase-agnostic gait. Set to ``False`` for deterministic
    evaluation / play. Default ``True``.
  """

  class_type: type[CommandTerm] = GaitPhaseCommand

  gait_freq_range: tuple[float, float] = (1.25, 1.75)
  max_speed: float = 1.25
  max_yaw_rate: float = 1.0
  randomize_phase: bool = True

  resampling_time_range: tuple[float, float] = (1e9, 1e9)

  gate_command_name: str | None = None
  gate_speed_threshold: float = 0.05

  freq_table: tuple[tuple[float, float], ...] | None = None
  """(speed m/s, stride Hz) points replacing the linear speed map, e.g. a reference
    gait's cadence. The yaw-rate map above still applies (whichever is faster).
    ``None`` keeps the linear map."""

  freq_action_name: str | None = None
  """Name of a ``GaitFreqAction`` term whose [0, 1] scalar sets the cadence,
    lerped across ``gait_freq_range``. When set, the commanded-speed -> frequency
    map is bypassed entirely (the standing snap still applies). ``None`` (the
    default) keeps the speed map, so locomotion and kick are unaffected."""

  def build(self, env: ManagerBasedRlEnv) -> GaitPhaseCommand:
    return GaitPhaseCommand(self, env)
