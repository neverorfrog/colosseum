from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

# Command axes (vx, vy, wz) of each TrueErrorVelocityCommandCfg.command_modes entry.
_MODE_AXES: dict[str, tuple[int, ...]] = {
  "stand": (), "vx": (0,), "vx_fast": (0,), "vx_back": (0,), "vx_slow": (0,), "vy": (1,), "wz": (2,),
  "vx_wz": (0, 2), "vx_vy": (0, 1), "vx_vy_wz": (0, 1, 2),
}


class TrueErrorVelocityCommand(UniformVelocityCommand):
  """UniformVelocityCommand with error metrics fixed to report true episode-mean error.

  The base class divides each step's instantaneous error by max_command_step
  (the number of steps in one command window), causing the reported metric to
  scale with episode_length / command_window. This subclass uses an incremental
  mean so the metric always equals the true mean tracking error (m/s, rad/s)
  regardless of episode length or early termination.

  Also splits the linear error into separate per-axis metrics (``error_vel_x``,
  ``error_vel_y``) alongside the combined ``error_vel_xy`` so forward vs lateral
  tracking can be diagnosed independently.

  Maintains an EMA low-pass of the base velocity in the body frame
  (``filtered_lin_vel`` / ``filtered_ang_vel``), mirroring t1.py. This is the
  velocity the error is measured against (via ``_tracking_*_b``) and the velocity
  the filtered tracking rewards read, so the logged error matches what the reward
  sees. Marching-in-place averages to ~0 and so earns neither tracking reward nor
  a low logged error, forcing sustained directed locomotion.

  Optional stop-cycle mode (``stop_cycle_period`` > 0): after walking for
  ``stop_cycle_period`` seconds the command is force-set to zero for
  ``stop_cycle_duration`` seconds, then a new walking command is sampled.
  This teaches the policy to handle standing→walking transitions from
  non-default joint configurations.
  """

  def __init__(self, cfg: TrueErrorVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._metric_steps = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_x"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_y"] = torch.zeros(self.num_envs, device=self.device)
    self.filtered_lin_vel = torch.zeros(self.num_envs, 3, device=self.device)
    self.filtered_ang_vel = torch.zeros(self.num_envs, 3, device=self.device)
    self.filtered_pelvis_ang_vel = torch.zeros(self.num_envs, 3, device=self.device)
    self._pelvis_body_id = (
      self.robot.find_bodies((cfg.pelvis_body_name,))[0][0]
      if cfg.pelvis_body_name is not None
      else None
    )
    self._command_target = torch.zeros(self.num_envs, 3, device=self.device)
    self._command_applied = torch.zeros(self.num_envs, 3, device=self.device)
    self._joystick_applied = torch.zeros(3, device=self.device)

    sc = cfg.stop_cycle_period
    if sc > 0:
      dt = self._env.step_dt
      self._sc_period_steps = int(sc / dt)
      self._sc_dur_steps = int(cfg.stop_cycle_duration / dt)
      self._sc_prob = cfg.stop_cycle_probability
      self._sc_timer = torch.randint(
        0, self._sc_period_steps + 1, (self.num_envs,), device=self.device
      )
      self._sc_stop_timer = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
      self._sc_forced_stop = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    else:
      self._sc_period_steps = None

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    if self.cfg.command_accel_limit is not None:
      self.vel_command_b[:] = self._command_target
    sc = self._sc_period_steps
    if sc is not None:
      # The stop-cycle timers are per-step state, so scope every advance and the
      # writes it gates to ``env_ids``: on the reset path this runs for the reset
      # envs only, and ticking the others here would shorten their walk phase and
      # trigger stops they hadn't earned.
      if env_ids is None:
        active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._sc_timer -= 1
      else:
        active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        active[env_ids] = True
        self._sc_timer[env_ids] -= 1
      triggered = (self._sc_timer <= 0) & ~self._sc_forced_stop & active
      if self._sc_prob < 1.0:
        triggered &= (
          torch.rand(self.num_envs, device=self.device) < self._sc_prob
        )
      if triggered.any():
        t_ids = triggered.nonzero(as_tuple=False).flatten()
        self._sc_forced_stop[t_ids] = True
        self._sc_stop_timer[t_ids] = self._sc_dur_steps
        self.vel_command_b[t_ids] = 0.0
        self.vel_command_w[t_ids] = 0.0
        self.is_standing_env[t_ids] = True

      still_stopped = self._sc_forced_stop & (self._sc_stop_timer > 0) & active
      if still_stopped.any():
        self._sc_stop_timer[still_stopped] -= 1
        self.vel_command_b[still_stopped] = 0.0
        self.vel_command_w[still_stopped] = 0.0
        self.is_standing_env[still_stopped] = True

      resumed = self._sc_forced_stop & (self._sc_stop_timer <= 0) & active
      if resumed.any():
        r_ids = resumed.nonzero(as_tuple=False).flatten()
        nj = len(r_ids)
        self._sc_forced_stop[r_ids] = False
        jitter = max(1, sc // 4)
        self._sc_timer[r_ids] = sc + torch.randint(
          0, jitter, (nj,), device=self.device
        )
        self._resample_command(r_ids)
        self.time_left[r_ids] = self.time_left[r_ids].uniform_(
          *self.cfg.resampling_time_range
        )

    super()._update_command(env_ids)
    if self.cfg.command_accel_limit is not None:
      self._limit_command(env_ids)

  def _limit_command(self, env_ids: torch.Tensor | None) -> None:
    """Raise each |command| axis at command_accel_limit; lowering or reversing is immediate."""
    target = self.vel_command_b
    kept = self._command_applied.abs() * (self._command_applied * target > 0)
    step = torch.tensor(self.cfg.command_accel_limit, device=self.device) * self._env.step_dt
    limited = target.sign() * torch.minimum(target.abs(), kept + step)
    ids = slice(None) if env_ids is None else env_ids
    self._command_applied[ids] = limited[ids]
    self.vel_command_b[:] = self._command_applied

  def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    super().compute(dt, env_ids)
    if (
      self.cfg.command_accel_limit is None
      or self._joystick_enabled is None
      or not self._joystick_enabled.value
    ):
      return
    idx = self._joystick_get_env_idx()
    if self._env.episode_length_buf[idx] == 0:
      self._joystick_applied[:] = 0.0
    target = self.vel_command_b[idx].clone()
    kept = self._joystick_applied.abs() * (self._joystick_applied * target > 0)
    step = torch.tensor(self.cfg.command_accel_limit, device=self.device) * self._env.step_dt
    self._joystick_applied = target.sign() * torch.minimum(target.abs(), kept + step)
    self.vel_command_b[idx] = self._joystick_applied

  def create_gui(self, *args, **kwargs) -> None:
    # mjlab's "Max" sliders have min 0.1: a zero range (no yaw command) crashes viser.
    ranges = self.cfg.ranges
    self.cfg.ranges = replace(ranges, **{
      k: (getattr(ranges, k)[0], max(getattr(ranges, k)[1], 0.1))
      for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")
    })
    try:
      super().create_gui(*args, **kwargs)
    finally:
      self.cfg.ranges = ranges

  def _tracking_lin_vel_b(self) -> torch.Tensor:
    return self.filtered_lin_vel

  def _tracking_ang_vel_b(self) -> torch.Tensor:
    return self.filtered_ang_vel

  def reset(self, env_ids):
    self.filtered_lin_vel[env_ids] = 0.0
    self.filtered_ang_vel[env_ids] = 0.0
    self.filtered_pelvis_ang_vel[env_ids] = 0.0
    self._command_applied[env_ids] = 0.0
    if self._sc_period_steps is not None:
      self._sc_forced_stop[env_ids] = False
      self._sc_timer[env_ids] = torch.randint(
        0, self._sc_period_steps + 1, (len(env_ids),), device=self.device
      )
      self._sc_stop_timer[env_ids] = 0
    return super().reset(env_ids)

  def _update_metrics(self) -> None:
    # Advance the EMA filter before computing the error metrics so error_vel_*
    # measure the same filtered velocity the reward (and any curriculum gate) use.
    fw = self.cfg.filter_weight
    self.filtered_lin_vel.mul_(1.0 - fw).add_(
      self.robot.data.root_link_lin_vel_b, alpha=fw
    )
    self.filtered_ang_vel.mul_(1.0 - fw).add_(
      self.robot.data.root_link_ang_vel_b, alpha=fw
    )
    if self._pelvis_body_id is not None:
      p_ang_b = quat_apply_inverse(
        self.robot.data.body_link_quat_w[:, self._pelvis_body_id],
        self.robot.data.body_link_ang_vel_w[:, self._pelvis_body_id],
      )
      self.filtered_pelvis_ang_vel.mul_(1.0 - fw).add_(p_ang_b, alpha=fw)
    lin_vel = self._tracking_lin_vel_b()
    ang_vel = self._tracking_ang_vel_b()
    lin_err = self.vel_command_b[:, :2] - lin_vel[:, :2]
    instant_x = torch.abs(lin_err[:, 0])
    instant_y = torch.abs(lin_err[:, 1])
    instant_xy = torch.norm(lin_err, dim=-1)
    instant_yaw = torch.abs(self.vel_command_b[:, 2] - ang_vel[:, 2])
    self._metric_steps += 1
    n = self._metric_steps
    self.metrics["error_vel_x"] += (instant_x - self.metrics["error_vel_x"]) / n
    self.metrics["error_vel_y"] += (instant_y - self.metrics["error_vel_y"]) / n
    self.metrics["error_vel_xy"] += (instant_xy - self.metrics["error_vel_xy"]) / n
    self.metrics["error_vel_yaw"] += (instant_yaw - self.metrics["error_vel_yaw"]) / n
    if self._sc_period_steps is not None:
      self.metrics["in_forced_stop"] = self._sc_forced_stop.float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.cfg.command_modes is not None:
      self._resample_modes(env_ids)
      self._command_target[env_ids] = self.vel_command_b[env_ids]
      self._reset_metric_accumulators(env_ids)
      return
    super()._resample_command(env_ids)
    if self.cfg.forward_upper_half:
      fwd_ids = env_ids[self.is_forward_env[env_ids]]
      hi = self.cfg.ranges.lin_vel_x[1]
      self.vel_command_b[fwd_ids, 0] = torch.empty(len(fwd_ids), device=self.device).uniform_(hi / 2, hi)
    if self.cfg.forward_turn_share > 0.0:
      fwd_ids = env_ids[self.is_forward_env[env_ids]]
      ids = fwd_ids[torch.rand(len(fwd_ids), device=self.device) < self.cfg.forward_turn_share]
      hi = min(self.cfg.forward_turn_max, self.cfg.ranges.ang_vel_z[1])
      self.vel_command_b[ids, 2] = torch.empty(len(ids), device=self.device).uniform_(-hi, hi)
    if self.cfg.rel_slow_axis_envs > 0.0:
      self._resample_slow_axis(env_ids)
    self._command_target[env_ids] = self.vel_command_b[env_ids]
    self._reset_metric_accumulators(env_ids)

  def _resample_slow_axis(self, env_ids: torch.Tensor) -> None:
    """Command one axis at a time at low speed, which the uniform box almost never does."""
    picked = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_slow_axis_envs
    ids = env_ids[picked]
    n = len(ids)
    self.is_forward_env[ids] = False
    self.is_heading_env[ids] = False
    self.is_world_env[ids] = False
    self.vel_command_b[ids] = 0.0
    axis = torch.randint(0, 3, (n,), device=self.device)
    hi = torch.tensor(self.cfg.slow_axis_max, device=self.device)[axis]
    magnitude = self.cfg.slow_axis_min + torch.rand(n, device=self.device) * (hi - self.cfg.slow_axis_min)
    sign = torch.randint(0, 2, (n,), device=self.device) * 2.0 - 1.0
    self.vel_command_b[ids, axis] = sign * magnitude
    self.vel_command_w[ids] = self.vel_command_b[ids]

  def _resample_modes(self, env_ids: torch.Tensor) -> None:
    """One command mode per resample, within the current ranges (see ``command_modes``)."""
    names = list(self.cfg.command_modes)
    weights = torch.tensor([self.cfg.command_modes[k] for k in names], device=self.device)
    mode = torch.multinomial(weights, len(env_ids), replacement=True)
    r = self.cfg.ranges
    lo = torch.tensor([r.lin_vel_x[0], r.lin_vel_y[0], r.ang_vel_z[0]], device=self.device)
    hi = torch.tensor([r.lin_vel_x[1], r.lin_vel_y[1], r.ang_vel_z[1]], device=self.device)
    cmd = torch.zeros(len(env_ids), 3, device=self.device)
    for i, name in enumerate(names):
      ids = (mode == i).nonzero().squeeze(1)
      axes = torch.tensor(_MODE_AXES[name], dtype=torch.long, device=self.device)
      if len(ids) == 0 or len(axes) == 0:
        continue
      n, k = len(ids), len(axes)
      # Fractions of each axis' limit, uniform over {s >= 0, sum(s) <= 1}: combined axes
      # share one budget. For a single axis this is uniform in [0, 1].
      e = torch.empty(n, k + 1, device=self.device).exponential_()
      s = (e / e.sum(1, keepdim=True))[:, :k]
      # Negative side with its share of the range, so one axis is uniform over [lo, hi].
      neg = torch.rand(n, k, device=self.device) * (hi[axes] - lo[axes]) < -lo[axes]
      top = hi[axes]
      if name == "vx_fast":
        s, neg = 0.5 + 0.5 * s, torch.zeros_like(neg)
      elif name == "vx_back":
        neg = torch.ones_like(neg)
      elif name == "vx_slow":
        top, neg = top.clamp(max=self.cfg.vx_slow_max), torch.zeros_like(neg)
      v = torch.where(neg, s * lo[axes], s * top)
      if any(self.cfg.command_mode_min):
        # Each active axis maps [0, limit] onto [floor, limit]; stand stays zero.
        floor = torch.tensor(self.cfg.command_mode_min, device=self.device)[axes]
        lim = torch.where(neg, -lo[axes], top)
        v = v.sign() * (floor + v.abs() * (1.0 - floor / lim))
      cmd[ids[:, None], axes] = v
    self.vel_command_b[env_ids] = cmd
    self.vel_command_w[env_ids] = cmd
    standing = torch.tensor([not _MODE_AXES[k] for k in names], device=self.device)
    self.is_standing_env[env_ids] = standing[mode]
    self.is_heading_env[env_ids] = False
    self.is_world_env[env_ids] = False
    self.is_forward_env[env_ids] = False

  def _reset_metric_accumulators(self, env_ids: torch.Tensor) -> None:
    self._metric_steps[env_ids] = 0
    self.metrics["error_vel_x"][env_ids] = 0.0
    self.metrics["error_vel_y"][env_ids] = 0.0
    self.metrics["error_vel_xy"][env_ids] = 0.0
    self.metrics["error_vel_yaw"][env_ids] = 0.0


@dataclass(kw_only=True)
class TrueErrorVelocityCommandCfg(UniformVelocityCommandCfg):
  # EMA weight for the base-velocity low-pass: filtered = w*raw + (1-w)*filtered.
  filter_weight: float = 0.10

  stop_cycle_period: float = 0.0
  """If > 0, seconds of walking before forcing a standing period (0 disables)."""

  stop_cycle_duration: float = 0.0
  """Seconds to stand before resampling a new walking command."""

  stop_cycle_probability: float = 1.0
  """Probability that a cycle-timer expiry actually triggers a forced stop."""

  forward_upper_half: bool = False
  """Forward-only envs sample vx in the upper half of the current lin_vel_x range."""

  forward_turn_share: float = 0.0
  """Share of forward-only envs that also turn while keeping vy at zero."""

  forward_turn_max: float = 1.5
  """Largest |wz| of those commands, capped by the current ang_vel_z range."""

  rel_slow_axis_envs: float = 0.0
  """Share of envs commanded on a single axis at low speed."""

  slow_axis_max: tuple[float, float, float] = (0.6, 0.5, 0.7)
  """Largest |vx|, |vy|, |wz| of those commands."""

  slow_axis_min: float = 0.1
  """Smallest magnitude of those commands."""

  command_accel_limit: tuple[float, float, float] | None = None
  """Fastest rise of |vx|, |vy|, |wz| per second. None applies commands at once."""

  command_modes: dict[str, float] | None = None
  """Weight of each mode in ``_MODE_AXES``, drawn once per resample. Replaces the
  sampling options above (heading, world, forward, slow-axis). Unused axes are zero,
  ``vx_fast`` is the upper half of the forward range, ``vx_slow`` forward up to
  ``vx_slow_max``, ``vx_back`` the backward range, and in combined modes the
  fractions of each axis' limit sum to at most 1, so e.g. full speed never comes with
  full turning."""

  vx_slow_max: float = 0.7
  """``command_modes`` only: largest vx of the ``vx_slow`` mode."""

  command_mode_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
  """``command_modes`` only: smallest |vx|, |vy|, |wz| of every active axis of a moving
  mode. The stand mode keeps zero."""

  pelvis_body_name: str | None = None
  """Optional pelvis body name for EMA-filtered pelvis angular velocity tracking."""

  def build(self, env: ManagerBasedRlEnv) -> TrueErrorVelocityCommand:
    return TrueErrorVelocityCommand(self, env)


