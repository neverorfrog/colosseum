"""Locomotion showcase video: a scripted tour of the twist command (walk, run, sidestep,
turn); used by every task with a ``twist`` command that sets it as its ``showcase``. A
world-frame twist command (``rel_world_envs=1``) gets a tour of
planar directions instead, relative to the robot's starting heading."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger

# (label, duration_s, vx, vy, wz)
LOCOMOTION_SCHEDULE: tuple[tuple[str, float, float, float, float], ...] = (
  ("Stand (0, 0, 0)", 3.0, 0.0, 0.0, 0.0),
  ("Walk slow (vx=+0.5)", 3.5, 0.5, 0.0, 0.0),
  ("Walk (vx=+1.0)", 3.5, 1.0, 0.0, 0.0),
  ("Run (vx=+2.0)", 3.5, 2.0, 0.0, 0.0),
  ("Stop (0, 0, 0)", 3.0, 0.0, 0.0, 0.0),
  ("Backward (vx=-0.5)", 3.5, -0.5, 0.0, 0.0),
  ("Sidestep Left (vy=+0.5)", 3.0, 0.0, 0.5, 0.0),
  ("Sidestep Right (vy=-0.5)", 3.0, 0.0, -0.5, 0.0),
  ("Turn Left (wz=+1.0)", 3.0, 0.0, 0.0, 1.0),
  ("Turn Right (wz=-1.0)", 3.0, 0.0, 0.0, -1.0),
  ("Walk + Turn (vx=+1.0, wz=+0.6)", 3.5, 1.0, 0.0, 0.6),
  ("Diagonal (vx=+0.8, vy=+0.4)", 3.0, 0.8, 0.4, 0.0),
  ("All 3 axes (vx=+0.6, vy=-0.3, wz=+0.5)", 3.5, 0.6, -0.3, 0.5),
  ("Final Stop (0, 0, 0)", 2.5, 0.0, 0.0, 0.0),
)

# (label, duration_s, vx, vy, wz=0), in the robot's starting heading frame.
WORLD_SCHEDULE: tuple[tuple[str, float, float, float, float], ...] = (
  ("Stand", 3.0, 0.0, 0.0, 0.0),
  ("Ahead slow (0.5, 0)", 4.0, 0.5, 0.0, 0.0),
  ("Ahead (1.0, 0)", 4.0, 1.0, 0.0, 0.0),
  ("Stop", 3.0, 0.0, 0.0, 0.0),
  ("Left (0, +0.6): turn 90 deg", 5.0, 0.0, 0.6, 0.0),
  ("Right (0, -0.6): turn 180 deg", 6.0, 0.0, -0.6, 0.0),
  ("Back (-0.6, 0): turn 90 deg", 5.0, -0.6, 0.0, 0.0),
  ("Ahead (0.8, 0): turn 180 deg", 6.0, 0.8, 0.0, 0.0),
  ("Diagonal (0.6, 0.6)", 6.0, 0.6, 0.6, 0.0),
  ("Final Stop", 3.0, 0.0, 0.0, 0.0),
)


# (terrain_kind, schedule) segments for terrain="rough"
ROUGH_SEGMENTS: tuple[tuple[str, tuple[tuple[str, float, float, float, float], ...]], ...] = (
  (
    "bumps",
    (
      ("Rough Bumps — Walk (vx=+1.0)", 4.0, 1.0, 0.0, 0.0),
      ("Rough Bumps — Turn (vx=+0.6, wz=+0.6)", 3.5, 0.6, 0.0, 0.6),
    ),
  ),
  (
    "random",
    (
      ("Random Rough — Walk (vx=+1.0)", 4.0, 1.0, 0.0, 0.0),
      ("Random Rough — Sidestep (vy=+0.5)", 3.0, 0.0, 0.5, 0.0),
    ),
  ),
  (
    "slope",
    (
      ("Slope 10 deg — Walk (vx=+1.0)", 5.0, 1.0, 0.0, 0.0),
      ("Slope 10 deg — Stop (0, 0, 0)", 2.5, 0.0, 0.0, 0.0),
    ),
  ),
  (
    "steps",
    (
      ("Stairs 5 cm — Walk (vx=+0.8)", 6.0, 0.8, 0.0, 0.0),
      ("Stairs 5 cm — Stop (0, 0, 0)", 2.5, 0.0, 0.0, 0.0),
    ),
  ),
)


def _rollout(
  task_name: str,
  checkpoint: Path,
  schedule: tuple[tuple[str, float, float, float, float], ...] | None,
  *,
  terrain_kind: str | None,
  device: str,
  t_offset: float = 0.0,
) -> tuple[list[tuple[np.ndarray, np.ndarray, str, str]], float, int]:
  """Roll out ``schedule`` (None: the twist tour) and return the render records, the
  step dt and the falls."""
  from dataclasses import replace

  from colosseum.config.types.task import get_task
  from colosseum.envs.colosseum_env import ColosseumEnv
  from colosseum.tasks.locomotion.evaluation import rough_terrain_cfg
  from colosseum.utils.policy import load_policy
  from colosseum.utils.showcase_video import RENDER_STRIDE

  task = get_task(task_name)
  env_cfg = task.play_env_cfg
  if "twist" not in env_cfg.commands:
    raise ValueError(f"Task '{task_name}' has no 'twist' command; cannot record locomotion showcase.")
  if terrain_kind is not None:
    env_cfg.scene = replace(
      env_cfg.scene, terrain=rough_terrain_cfg(terrain_kind, num_rows=1, num_cols=1)
    )
    env_cfg.sim = replace(env_cfg.sim, nconmax=max(env_cfg.sim.nconmax, 128))

  cmd_cfg = env_cfg.commands["twist"]
  accel_limit = getattr(cmd_cfg, "command_accel_limit", None) or (0.7, 0.7, 1.5)
  env_cfg.scene.num_envs = 1
  env_cfg.episode_length_s = 120.0
  env_cfg.events.pop("push_robot", None)
  if hasattr(cmd_cfg, "stop_cycle_probability"):
    cmd_cfg.stop_cycle_probability = 0.0
  cmd_cfg.resampling_time_range = (1000.0, 1000.0)
  if hasattr(cmd_cfg, "command_accel_limit"):
    cmd_cfg.command_accel_limit = None
  cmd_cfg.heading_command = False
  cmd_cfg.ranges.heading = None

  env = ColosseumEnv(cfg=env_cfg, device=device)
  policy = load_policy(task, env, device, str(checkpoint))
  robot = env.scene["robot"]
  ct = env.command_manager.get_term("twist")
  dt = env.step_dt

  obs, _ = env.reset()
  if hasattr(policy, "reset"):
    policy.reset()
  world = getattr(cmd_cfg, "rel_world_envs", 0.0) >= 1.0
  if schedule is None:
    schedule = WORLD_SCHEDULE if world else LOCOMOTION_SCHEDULE
  # The start heading frame of WORLD_SCHEDULE.
  h0 = float(robot.data.heading_w[0])
  c0, s0 = math.cos(h0), math.sin(h0)
  # Empty mocap arrays fail to convert on CPU (warp vec3f), so skip them.
  nmocap = env.sim.mj_model.nmocap

  cur_cmd = [0.0, 0.0, 0.0]
  records: list[tuple[np.ndarray, np.ndarray, str, str]] = []
  step_idx = 0
  falls = 0

  for label, dur_s, tvx, tvy, twz in schedule:
    n_steps = int(round(dur_s / dt))
    target = (tvx, tvy, twz)
    for _ in range(n_steps):
      for i in range(3):
        if target[i] == 0.0:
          cur_cmd[i] = 0.0
        else:
          max_delta = float(accel_limit[i]) * dt
          diff = target[i] - cur_cmd[i]
          cur_cmd[i] = target[i] if abs(diff) <= max_delta else cur_cmd[i] + math.copysign(max_delta, diff)

      if world:
        # The command term rotates vel_command_w into the body frame every step.
        ct.vel_command_w[:, 0] = c0 * cur_cmd[0] - s0 * cur_cmd[1]
        ct.vel_command_w[:, 1] = s0 * cur_cmd[0] + c0 * cur_cmd[1]
        ct.vel_command_w[:, 2] = 0.0
        ct.is_world_env[:] = True
        ct.is_standing_env[:] = False
      else:
        ct.vel_command_b[:, 0] = cur_cmd[0]
        ct.vel_command_b[:, 1] = cur_cmd[1]
        ct.vel_command_b[:, 2] = cur_cmd[2]
      if hasattr(ct, "_command_target"):
        ct._command_target[:] = ct.vel_command_b
      if hasattr(ct, "_command_applied"):
        ct._command_applied[:] = ct.vel_command_b

      with torch.inference_mode():
        act = policy(obs)
      obs, _, term, _, _ = env.step(act)
      falls += int(term.sum().item())

      if step_idx % RENDER_STRIDE == 0:
        qpos = env.sim.data.qpos[0].detach().cpu().numpy().copy()
        mocap = (
          env.sim.data.mocap_pos[0].detach().cpu().numpy().copy()
          if nmocap
          else np.zeros((0, 3))
        )
        if world:
          v_w = robot.data.root_link_lin_vel_w[0]
          vx, vy = v_w[0].item(), v_w[1].item()
          w_z = robot.data.root_link_ang_vel_w[0, 2].item()
          actual = (c0 * vx + s0 * vy, -s0 * vx + c0 * vy, w_z)
        else:
          v = robot.data.root_link_lin_vel_b[0]
          w_b = robot.data.root_link_ang_vel_b[0]
          actual = (v[0].item(), v[1].item(), w_b[2].item())
        records.append((
          qpos,
          mocap,
          f"{label}   (t={t_offset + step_idx * dt:4.1f}s)",
          f"cmd: ({cur_cmd[0]:+.2f}, {cur_cmd[1]:+.2f}, {cur_cmd[2]:+.2f})   "
          f"actual: ({actual[0]:+.2f}, {actual[1]:+.2f}, {actual[2]:+.2f})",
        ))
      step_idx += 1

  # Release CUDA memory immediately before CPU rendering.
  env.close()
  del policy, env
  if torch.cuda.is_available():
    torch.cuda.empty_cache()
  return records, dt, falls


def record_locomotion_showcase(
  task_name: str,
  checkpoint: Path,
  out_path: Path,
  *,
  step: int | None = None,
  device: str = "cuda:0",
  num_workers: int = 6,
  lp_threads: int = 4,
  terrain: str = "flat",
) -> Path:
  """Roll out a locomotion checkpoint across all command combos (or rough terrains) and
  write an MP4 atomically."""
  from colosseum.utils.showcase_video import RENDER_STRIDE, render_frames, write_video

  t0 = time.perf_counter()
  if terrain == "flat":
    segments: tuple[tuple[str | None, tuple | None], ...] = ((None, None),)
  elif terrain == "rough":
    segments = ROUGH_SEGMENTS
  else:
    raise ValueError(f"Unknown terrain '{terrain}' (expected 'flat' or 'rough')")
  title = f"{task_name} @ {step / 1e6:.0f}M" if step is not None else checkpoint.stem
  if terrain != "flat":
    title = f"{title} ({terrain})"

  frames: list[np.ndarray] = []
  falls = 0
  t_offset = 0.0
  dt = 0.02
  for terrain_kind, schedule in segments:
    records, dt, seg_falls = _rollout(
      task_name, checkpoint, schedule, terrain_kind=terrain_kind, device=device, t_offset=t_offset
    )
    falls += seg_falls
    t_offset += sum(seg[1] for seg in schedule) if schedule else 0.0
    frames += render_frames(
      task_name, records, title, num_workers=num_workers, lp_threads=lp_threads, terrain_kind=terrain_kind
    )
  write_video(frames, int(round(1.0 / (dt * RENDER_STRIDE))), out_path)
  elapsed = time.perf_counter() - t0
  logger.info(
    f"Showcase video saved: {out_path} ({len(frames)} frames, falls={falls}, "
    f"{out_path.stat().st_size / 1e6:.2f} MB in {elapsed:.1f}s)"
  )
  return out_path
