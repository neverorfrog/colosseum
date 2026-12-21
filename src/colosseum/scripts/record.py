"""Record a tracking policy through the clips of a motion set: the retargeted reference in
``motions/<robot>/retargeted/<set>/`` -> the simulated robot in ``motions/<robot>/tracked/<set>/``,
physically consistent by construction.

One deterministic pass per clip from its first frame. A fall drops the last
``FALL_MARGIN_S`` before it; a clip with less than ``MIN_DURATION_S`` left is not written.

Usage:
    pixi run record --checkpoint logs/t2-tracking/<run>/checkpoints/final.pt
    pixi run record --checkpoint ... --set bones/walk_ff_loop_180_R_001__A049
"""

from __future__ import annotations

import dataclasses
import importlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
import yaml
from loguru import logger

import colosseum.tasks  # noqa: F401  (registers the tasks)
from colosseum.config.types.task import get_task
from colosseum.utils import motions
from colosseum.utils.policy import load_policy

FALL_MARGIN_S = 1.0
MIN_DURATION_S = 3.0


@dataclass
class RecordConfig:
  checkpoint: Path
  """A tracking run's checkpoint (``logs/<task>/<run>/checkpoints/*.pt``) or registered
  model (``models/<task>/<name>/*.pt``)."""
  set: str | None = None
  """Set or ``set/clip`` to record; default the run's ``--task.motion-set``."""
  device: str = "cuda:0"


def rollout(task, checkpoint: Path, device: str) -> tuple[np.ndarray, float, int | None]:
  """(qpos (T, nq), fps, frame of the fall or None) of one pass through the task's clip."""
  env_cfg = task.play_env_cfg
  env_cfg.scene.num_envs = 1
  env_cfg.terminations.pop("motion_end", None)  # keep the last frame instead of resetting
  env = env_cfg.class_type(cfg=env_cfg, device=device)
  try:
    policy = load_policy(task, env, device, str(checkpoint))
    robot, command = env.scene["robot"], env.command_manager.get_term("motion")
    n = int(command.motion.time_step_total)
    env.reset()
    env_ids = torch.arange(1, device=device)
    command.reset_to_frame(env_ids, 0)
    env.sim.forward()
    command.update_relative_body_poses()
    obs = env.observation_manager.compute()

    def state() -> np.ndarray:
      root = robot.data.root_link_pos_w - env.scene.env_origins
      return torch.cat([root, robot.data.root_link_quat_w, robot.data.joint_pos], -1)[0].cpu().numpy()

    qpos, fall = [state()], None
    with torch.inference_mode():
      for t in range(n - 1):
        obs, _, terminated, _, _ = env.step(policy(obs))
        if terminated[0]:
          fall = t + 1
          break
        command.set_time_steps(env_ids, command.time_steps.clamp(max=n - 1))
        qpos.append(state())
    return np.stack(qpos), 1.0 / env.step_dt, fall
  finally:
    env.close()


def main(cfg: RecordConfig) -> None:
  config = next(p for p in (cfg.checkpoint.parent / "config.yaml", cfg.checkpoint.parents[1] / "config.yaml") if p.is_file())
  run = yaml.safe_load(config.read_text())["task"]
  task = get_task(run["name"])
  if not hasattr(task, "motion_set"):
    raise ValueError(f"{task.name} has no motion_set to record")
  selector = cfg.set or run.get("motion_set")
  if selector is None:
    raise ValueError(f"{cfg.checkpoint}: the run saved no motion_set; pass --set")
  robot = task.name.split("-")[0]
  constants = importlib.import_module(f"colosseum.robots.{robot}.constants")
  model = constants.get_spec().compile()
  set_, clips = motions.select(selector)
  out = motions.motion_dir(robot, set_, "tracked")
  for clip in clips:
    clip_task = dataclasses.replace(task, motion_set=f"{set_}/{clip.name}", motion_stage="retargeted")
    qpos, fps, fall = rollout(clip_task, cfg.checkpoint, cfg.device)
    if fall is not None:
      qpos = qpos[: max(fall - int(FALL_MARGIN_S * fps), 0)]
      if len(qpos) < MIN_DURATION_S * fps:
        logger.warning(f"{clip.name}: fell at {fall / fps:.1f} s, too short to keep; not written")
        continue
    motions.save(model, constants.JOINT_NAMES, qpos, fps, out / f"{clip.name}.npz")
    logger.info(f"{clip.name}: {len(qpos) / fps:.1f} s" + (f" (fell at {fall / fps:.1f} s)" if fall else ""))


if __name__ == "__main__":
  main(tyro.cli(RecordConfig))
