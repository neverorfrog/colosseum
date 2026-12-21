"""Locomotion evaluation cases: prescribed twists, stopping and push recovery.

Each registered locomotion task exposes EvaluationCfg as task.evaluation.
Commands are installed by a normal command term before observations are built.
"""

from dataclasses import dataclass, replace

import torch
from mjlab.managers import MetricsTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import (
  hf_pyramid_slope,
  perlin_noise,
  pyramid_stairs,
  random_rough,
)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from colosseum.evaluation import prepare_env
from colosseum.tasks.locomotion.mdp.metrics import (
  arm_hang_stats,
  arm_posture_stats,
  arm_swing_stats,
  base_rp_rate_hf_rms,
  base_rp_rate_rms,
  base_rp_rate_spikes,
  foot_impact_stats,
  gait_regularity_stats,
  gait_step_stats,
  rotation_coupling_stats,
  slow_push_quality,
  standing_pose_stats,
  standing_yaw_drift_deg,
  start_quality,
  stop_quality,
  trunk_tilt_rms_deg,
)
from colosseum.tasks.locomotion.mdp.velocity_command import (
  TrueErrorVelocityCommand,
  TrueErrorVelocityCommandCfg,
)


class ScheduledTwist(TrueErrorVelocityCommand):
  def __init__(self, cfg: "ScheduledTwistCfg", env):
    super().__init__(cfg, env)
    if cfg.phase_jitter_s > 0.0 and self.num_envs > 1:
      self._phase_offset = torch.linspace(
        0.0, cfg.phase_jitter_s, self.num_envs, device=self.device
      )
    else:
      self._phase_offset = torch.zeros(self.num_envs, device=self.device)
    stop_starts = [
      start_s
      for start_s, vx, vy, wz in cfg.schedule
      if start_s > 0.0 and vx == 0.0 and vy == 0.0 and wz == 0.0
    ]
    self.stop_time_s = (
      stop_starts[-1] + self._phase_offset if stop_starts else None
    )

  def _resample_command(self, env_ids):
    # The schedule, not stochastic resampling, owns these commands.
    self.vel_command_b[env_ids] = 0.0
    self._command_target[env_ids] = 0.0
    self._command_applied[env_ids] = 0.0

  def _update_command(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    times = self._env.episode_length_buf[ids] * self._env.step_dt
    offsets = self._phase_offset[ids]
    command = torch.zeros_like(self.vel_command_b[ids])
    for start_s, vx, vy, wz in self.cfg.schedule:
      trigger = start_s + offsets if start_s > 0.0 else start_s
      value = command.new_tensor((vx, vy, wz))
      command = torch.where((times >= trigger)[..., None], value, command)
    self.vel_command_b[ids] = command
    self._command_target[ids] = command
    self.vel_command_w[ids] = command
    self.is_standing_env[ids] = False
    self.is_heading_env[ids] = False
    self.is_forward_env[ids] = False
    super()._update_command(env_ids)


@dataclass(kw_only=True)
class ScheduledTwistCfg(TrueErrorVelocityCommandCfg):
  schedule: tuple[tuple[float, float, float, float], ...] = ((0.0, 0.0, 0.0, 0.0),)
  phase_jitter_s: float = 0.0
  """Deterministic per-env offset across [0, phase_jitter_s] applied to transitions after t=0."""

  def build(self, env):
    return ScheduledTwist(self, env)


def velocity_kick(env, env_ids, *, at_s: float, velocity_y: float):
  """One lateral velocity impulse per episode, on the selected control step."""
  step = max(1, round(at_s / env.step_dt))
  ids = (env.episode_length_buf == step).nonzero(as_tuple=False).flatten()
  if len(ids):
    robot = env.scene["robot"]
    velocity = robot.data.root_link_vel_w[ids].clone()
    velocity[:, 1] += velocity_y
    robot.write_root_link_velocity_to_sim(velocity, env_ids=ids)


def slow_wrench_push(
  env,
  env_ids,
  *,
  start_s: float = 2.0,
  ramp_s: float = 0.5,
  hold_s: float = 1.5,
  force_x: float = -40.0,
):
  """Slow ramped sagittal force on the root body along current heading."""
  del env_ids
  robot = env.scene["robot"]
  t = env.episode_length_buf.float() * env.step_dt
  end_s = start_s + ramp_s + hold_s
  ramp = ((t - start_s) / max(ramp_s, 1e-6)).clamp(0.0, 1.0)
  active = (t >= start_s) & (t < end_s)
  fx = torch.where(active, force_x * ramp, 0.0)
  h = robot.data.heading_w
  forces = torch.zeros((env.num_envs, 1, 3), device=env.device)
  forces[:, 0, 0] = fx * h.cos()
  forces[:, 0, 1] = fx * h.sin()
  torques = torch.zeros_like(forces)
  robot.write_external_wrench_to_sim(forces, torques, body_ids=[0])


def rough_terrain_cfg(
  kind: str, *, num_rows: int = 2, num_cols: int = 2, size: tuple[float, float] = (12.0, 12.0)
) -> TerrainEntityCfg:
  """Deterministic single-type rough terrain patch for evaluation and showcase videos."""
  sub_map = {
    "bumps": perlin_noise(
      height_range=(0.06, 0.08), scale=20.0, border_width=0.0, base_thickness_ratio=1000.0
    ),
    "random": random_rough(
      noise_range=(0.02, 0.04),
      noise_step=0.005,
      downsampled_scale=0.2,
      border_width=0.0,
      scale_with_difficulty=False,
      base_thickness_ratio=1000.0,
    ),
    "slope": hf_pyramid_slope(
      slope_range=(0.15, 0.18), platform_width=2.0, base_thickness_ratio=100.0
    ),
    "steps": pyramid_stairs(
      step_height_range=(0.04, 0.06), step_width=0.3, platform_width=2.0
    ),
  }
  if kind not in sub_map:
    raise ValueError(f"Unknown rough terrain kind '{kind}' (expected one of {tuple(sub_map)})")
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=size,
      border_width=4.0,
      num_rows=num_rows,
      num_cols=num_cols,
      curriculum=False,
      seed=0,
      sub_terrains={kind: sub_map[kind]},
      add_lights=True,
    ),
  )


@dataclass(frozen=True)
class EvaluationCfg:
  duration_s: float = 8.0
  stand_duration_s: float = 20.0
  start_duration_s: float = 4.5
  start_at_s: float = 1.5
  start_accel_limit: tuple[float, float, float] = (0.7, 0.7, 1.5)
  forward_speeds: tuple[float, ...] = (0.3, 0.5, 0.6, 1.0, 1.5, 2.0)
  backward_speeds: tuple[float, ...] = (-0.5,)
  lateral_speeds: tuple[float, ...] = (-0.5, 0.5, 1.0)
  turn_rates: tuple[float, ...] = (-1.0, -0.5, 0.5, 1.0)
  stop_from_speed: float = 1.0
  stop_speeds: tuple[tuple[str, float], ...] = (
    ("stop_slow", 0.5),
    ("stop", 1.0),
    ("stop_fast", 1.5),
  )
  stop_turn_rate: float = 1.5
  stop_at_s: float = 3.0
  stop_phase_jitter_s: float = 0.8
  stop_duration_s: float = 7.0
  push_at_s: float = 3.0
  push_velocity_y: float = 0.5
  slow_push_force_n: float = 40.0
  slow_push_start_s: float = 2.0
  slow_push_ramp_s: float = 0.5
  slow_push_hold_s: float = 1.5
  slow_push_duration_s: float = 6.5
  real_actuator_lag_steps: int = 3
  real_obs_lag_steps: int = 1
  """Policy-step observation delay on real_* stress cases (1 step = 20 ms, + 15 ms actuator = 35 ms)."""
  keep_events: tuple[str, ...] = ("reset_base", "reset_robot_joints")
  """Nominal physics and task resets; omit training DR and unscheduled pushes."""
  include_rough: bool = False
  """Append the 4 rough-terrain stress cases (bumps, random, slope, steps)."""

  def cases(self, task):
    base = prepare_env(
      task.train_env_cfg, duration_s=self.duration_s, keep_events=self.keep_events
    )
    base.scene.terrain = TerrainEntityCfg()
    base.metrics = dict(base.metrics or {})
    base.metrics.update(
      {
        "eval/rp_rate_rms": MetricsTermCfg(func=base_rp_rate_rms, reduce="last"),
        "eval/rp_rate_hf_rms": MetricsTermCfg(func=base_rp_rate_hf_rms, reduce="last"),
        "eval/rp_rate_spikes_per_min": MetricsTermCfg(func=base_rp_rate_spikes),
        "eval/arm_shoulder_std_deg": MetricsTermCfg(
          func=arm_swing_stats,
          params={"kind": "shoulder_pitch_std_deg"},
          reduce="last",
        ),
        "eval/arm_shoulder_p2p_deg": MetricsTermCfg(
          func=arm_swing_stats,
          params={"kind": "shoulder_pitch_p2p_deg"},
          reduce="last",
        ),
        "eval/arm_shoulder_asym_deg": MetricsTermCfg(
          func=arm_swing_stats,
          params={"kind": "shoulder_pitch_asym_deg"},
          reduce="last",
        ),
        "eval/trunk_roll_rms_deg": MetricsTermCfg(
          func=trunk_tilt_rms_deg,
          params={"kind": "roll"},
          reduce="last",
        ),
        "eval/trunk_pitch_rms_deg": MetricsTermCfg(
          func=trunk_tilt_rms_deg,
          params={"kind": "pitch"},
          reduce="last",
        ),
        "eval/cadence_hz": MetricsTermCfg(
          func=gait_step_stats,
          params={"kind": "cadence_hz"},
          reduce="last",
        ),
        "eval/stance_knee_mean_deg": MetricsTermCfg(
          func=gait_step_stats,
          params={"kind": "stance_knee_mean_deg"},
          reduce="last",
        ),
        "eval/arm_abduction_deg": MetricsTermCfg(
          func=arm_posture_stats,
          params={"kind": "abduction_deg"},
          reduce="last",
        ),
        "eval/arm_elbow_bend_mean_deg": MetricsTermCfg(
          func=arm_posture_stats,
          params={"kind": "elbow_bend_mean_deg"},
          reduce="last",
        ),
        "eval/arm_elbow_bend_p2p_deg": MetricsTermCfg(
          func=arm_posture_stats,
          params={"kind": "elbow_bend_p2p_deg"},
          reduce="last",
        ),
        "eval/arm_hang_deg": MetricsTermCfg(
          func=arm_hang_stats,
          params={"kind": "upper_arm_hang_deg"},
          reduce="last",
        ),
        "eval/wrist_ahead_cm": MetricsTermCfg(
          func=arm_hang_stats,
          params={"kind": "wrist_ahead_cm"},
          reduce="last",
        ),
        "eval/isi_cv": MetricsTermCfg(
          func=gait_regularity_stats,
          params={"kind": "isi_cv"},
          reduce="last",
        ),
        "eval/step_len_cv": MetricsTermCfg(
          func=gait_regularity_stats,
          params={"kind": "step_len_cv"},
          reduce="last",
        ),
        "eval/ds_pause_max_s": MetricsTermCfg(
          func=gait_regularity_stats,
          params={"kind": "ds_pause_max_s"},
          reduce="last",
        ),
        "eval/step_alternation": MetricsTermCfg(
          func=gait_regularity_stats,
          params={"kind": "step_alternation"},
          reduce="last",
        ),
        "eval/waist_yaw_rms_deg": MetricsTermCfg(
          func=rotation_coupling_stats,
          params={"kind": "waist_yaw_rms_deg"},
          reduce="last",
        ),
        "eval/waist_yaw_max_deg": MetricsTermCfg(
          func=rotation_coupling_stats,
          params={"kind": "waist_yaw_max_deg"},
          reduce="last",
        ),
        "eval/pelvis_yaw_lag_rad_s": MetricsTermCfg(
          func=rotation_coupling_stats,
          params={"kind": "pelvis_yaw_lag_rad_s"},
          reduce="last",
        ),
        "eval/touchdown_force_n": MetricsTermCfg(
          func=foot_impact_stats,
          params={"kind": "touchdown_mean_n"},
          reduce="last",
        ),
        "eval/foot_force_peak_n": MetricsTermCfg(
          func=foot_impact_stats,
          params={"kind": "peak_force_n"},
          reduce="last",
        ),
      }
    )

    def case(
      schedule,
      duration=None,
      *,
      phase_jitter_s: float = 0.0,
      accel_limit: tuple[float, float, float] | None = None,
    ):
      cfg = prepare_env(base, duration_s=duration)
      original = cfg.commands["twist"]
      cfg.commands["twist"] = ScheduledTwistCfg(
        entity_name=original.entity_name,
        resampling_time_range=(self.duration_s + self.stand_duration_s,) * 2,
        ranges=UniformVelocityCommandCfg.Ranges(
          lin_vel_x=(0.0, 0.0),
          lin_vel_y=(0.0, 0.0),
          ang_vel_z=(0.0, 0.0),
        ),
        heading_command=False,
        command_accel_limit=accel_limit,
        schedule=tuple(schedule),
        phase_jitter_s=phase_jitter_s,
      )
      # Head perturbations are a training action, not prescribed evaluation inputs.
      head = cfg.actions.get("head_perturb")
      if head is not None:
        head.enabled = False
      return cfg

    cases = {
      "default": case(((0.0, self.stop_from_speed, 0.0, 0.0),)),
      "stand": case(((0.0, 0.0, 0.0, 0.0),), self.stand_duration_s),
    }
    cases["stand"].metrics.update(
      {
        "eval/yaw_drift_deg": MetricsTermCfg(func=standing_yaw_drift_deg, reduce="last"),
        "eval/stand_hip_yaw_abs_deg": MetricsTermCfg(
          func=standing_pose_stats,
          params={"kind": "hip_yaw_abs_deg"},
          reduce="last",
        ),
        "eval/stand_feet_stagger_m": MetricsTermCfg(
          func=standing_pose_stats,
          params={"kind": "feet_stagger_m"},
          reduce="last",
        ),
      }
    )

    # Ramped starts from standing (captures late-step "fall before stepping" failure).
    orig_accel = getattr(base.commands["twist"], "command_accel_limit", None)
    ramp_accel = orig_accel or self.start_accel_limit
    for start_name, target_vx, direction in (
      ("start_fwd", 1.0, 1.0),
      ("start_back", -0.5, -1.0),
    ):
      scfg = case(
        ((0.0, 0.0, 0.0, 0.0), (self.start_at_s, target_vx, 0.0, 0.0)),
        duration=self.start_duration_s,
        accel_limit=ramp_accel,
      )
      scfg.metrics.update(
        {
          "eval/start_first_step_s": MetricsTermCfg(
            func=start_quality,
            params={
              "kind": "first_step_s",
              "start_at_s": self.start_at_s,
              "direction": direction,
            },
            reduce="last",
          ),
          "eval/start_com_ahead_cm": MetricsTermCfg(
            func=start_quality,
            params={
              "kind": "com_ahead_cm",
              "start_at_s": self.start_at_s,
              "direction": direction,
            },
            reduce="last",
          ),
          "eval/start_z_drop_cm": MetricsTermCfg(
            func=start_quality,
            params={
              "kind": "z_drop_cm",
              "start_at_s": self.start_at_s,
              "direction": direction,
            },
            reduce="last",
          ),
          "eval/start_pitch_delta_peak_deg": MetricsTermCfg(
            func=start_quality,
            params={
              "kind": "pitch_delta_peak_deg",
              "start_at_s": self.start_at_s,
              "direction": direction,
            },
            reduce="last",
          ),
        }
      )
      cases[start_name] = scfg

    # Phase-spread mid-stride stops across the full gait cycle (forward + pure rotation).
    stop_specs = [
      (name, (vx, 0.0, 0.0), None) for name, vx in self.stop_speeds
    ] + [("stop_turn", (0.0, 0.0, self.stop_turn_rate), 0.10)]
    for stop_name, (svx, svy, swz), yaw_tol in stop_specs:
      stcfg = case(
        ((0.0, svx, svy, swz), (self.stop_at_s, 0.0, 0.0, 0.0)),
        duration=self.stop_duration_s,
        phase_jitter_s=self.stop_phase_jitter_s,
      )
      settle_params = {"kind": "settle_s", "stop_at_s": self.stop_at_s}
      if yaw_tol is not None:
        settle_params["yaw_tol"] = yaw_tol
      stcfg.metrics.update(
        {
          "eval/stop_settle_s": MetricsTermCfg(
            func=stop_quality,
            params=settle_params,
            reduce="last",
          ),
          "eval/stop_min_pitch_deg": MetricsTermCfg(
            func=stop_quality,
            params={"kind": "min_pitch_deg", "stop_at_s": self.stop_at_s},
            reduce="last",
          ),
          "eval/stop_brake_roll_max_deg": MetricsTermCfg(
            func=stop_quality,
            params={"kind": "brake_roll_max_deg", "stop_at_s": self.stop_at_s},
            reduce="last",
          ),
          "eval/stop_waist_roll_max_deg": MetricsTermCfg(
            func=stop_quality,
            params={"kind": "waist_roll_max_deg", "stop_at_s": self.stop_at_s},
            reduce="last",
          ),
          "eval/stop_foot_slip_max": MetricsTermCfg(
            func=stop_quality,
            params={"kind": "foot_slip_max", "stop_at_s": self.stop_at_s},
            reduce="last",
          ),
          "eval/stop_feet_stagger_m": MetricsTermCfg(
            func=stop_quality,
            params={"kind": "feet_stagger_m", "stop_at_s": self.stop_at_s},
            reduce="last",
          ),
        }
      )
      cases[stop_name] = stcfg
    for vx in self.forward_speeds:
      cases[f"forward_{vx:g}"] = case(((0.0, vx, 0.0, 0.0),))
    for vx in self.backward_speeds:
      cases[f"backward_{vx:g}"] = case(((0.0, vx, 0.0, 0.0),))
    for vy in self.lateral_speeds:
      cases[f"lateral_{vy:g}"] = case(((0.0, 0.0, vy, 0.0),))
    for wz in self.turn_rates:
      cases[f"turn_{wz:g}"] = case(((0.0, 0.0, 0.0, wz),))
    for name in ("stand", "default"):
      cfg = prepare_env(cases[name])
      cfg.events["evaluation_push"] = EventTermCfg(
        func=velocity_kick,
        mode="step",
        params={"at_s": self.push_at_s, "velocity_y": self.push_velocity_y},
      )
      cases["push_stand" if name == "stand" else "push_walk"] = cfg
    # Slow sustained sagittal pulls while standing (captures backward tipping / late recovery step).
    sp_end = self.slow_push_start_s + self.slow_push_ramp_s + self.slow_push_hold_s
    for sp_name, sp_fx in (
      ("slow_push_back", -self.slow_push_force_n),
      ("slow_push_fwd", self.slow_push_force_n),
    ):
      spcfg = case(((0.0, 0.0, 0.0, 0.0),), duration=self.slow_push_duration_s)
      spcfg.events["evaluation_slow_push"] = EventTermCfg(
        func=slow_wrench_push,
        mode="step",
        params={
          "start_s": self.slow_push_start_s,
          "ramp_s": self.slow_push_ramp_s,
          "hold_s": self.slow_push_hold_s,
          "force_x": sp_fx,
        },
      )
      spcfg.metrics.update(
        {
          "eval/slow_push_first_step_s": MetricsTermCfg(
            func=slow_push_quality,
            params={"kind": "first_step_s", "start_s": self.slow_push_start_s, "end_s": sp_end},
            reduce="last",
          ),
          "eval/slow_push_peak_pitch_deg": MetricsTermCfg(
            func=slow_push_quality,
            params={"kind": "peak_pitch_deg", "start_s": self.slow_push_start_s, "end_s": sp_end},
            reduce="last",
          ),
          "eval/slow_push_min_pitch_deg": MetricsTermCfg(
            func=slow_push_quality,
            params={"kind": "min_pitch_deg", "start_s": self.slow_push_start_s, "end_s": sp_end},
            reduce="last",
          ),
          "eval/slow_push_com_max_cm": MetricsTermCfg(
            func=slow_push_quality,
            params={"kind": "com_max_cm", "start_s": self.slow_push_start_s, "end_s": sp_end},
            reduce="last",
          ),
        }
      )
      cases[sp_name] = spcfg
    for name in ("stand", "forward_1", "backward_-0.5"):
      if name not in cases:
        continue
      cfg = prepare_env(cases[name])
      for group_name in ("actor", "estimator"):
        group = cfg.observations.get(group_name)
        if group is None:
          continue
        group.enable_corruption = True
        for term_name, term in group.terms.items():
          if hasattr(term, "delay_min_lag"):
            lag = 0 if term_name in ("actions", "command", "gait_phase") else self.real_obs_lag_steps
            term.delay_min_lag = lag
            term.delay_max_lag = lag
            term.delay_update_period = 0
      robot = cfg.scene.entities.get("robot")
      if robot is not None and robot.articulation is not None:
        robot.articulation = replace(
          robot.articulation,
          actuators=tuple(
            replace(
              a,
              delay_min_lag=self.real_actuator_lag_steps,
              delay_max_lag=self.real_actuator_lag_steps,
            )
            if hasattr(a, "delay_min_lag") and hasattr(a, "delay_max_lag")
            else a
            for a in robot.articulation.actuators
          ),
        )
      cases[f"real_{name}"] = cfg
    if self.include_rough:
      for kind, speed in (("bumps", 1.0), ("random", 1.0), ("slope", 1.0), ("steps", 0.8)):
        rcfg = case(((0.0, speed, 0.0, 0.0),))
        rcfg.scene = replace(rcfg.scene, terrain=rough_terrain_cfg(kind))
        rcfg.sim = replace(rcfg.sim, nconmax=max(rcfg.sim.nconmax, 128))
        cases[f"rough_{kind}"] = rcfg
    return cases
