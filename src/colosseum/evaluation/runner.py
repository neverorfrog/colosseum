"""Evaluate any task using its environment config and existing episode metrics."""

from __future__ import annotations

import dataclasses
import gc
import json
import math
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from colosseum.evaluation.report import format_case_progress, format_report


def snapshot(value):
  """Serialize effective configs, including callable identities."""
  if dataclasses.is_dataclass(value) and not isinstance(value, type):
    return {f.name: snapshot(getattr(value, f.name)) for f in dataclasses.fields(value)}
  if isinstance(value, dict):
    return {str(k): snapshot(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [snapshot(v) for v in value]
  if isinstance(value, Path):
    return str(value)
  if isinstance(value, float) and not math.isfinite(value):
    return None
  if value is None or isinstance(value, (str, int, float, bool)):
    return value
  if callable(value):
    return f"{value.__module__}:{value.__qualname__}"
  return str(value)


def write_json(path: Path, value) -> None:
  temporary = path.with_name(path.name + ".tmp")
  temporary.write_text(json.dumps(snapshot(value), indent=2, allow_nan=False) + "\n")
  temporary.replace(path)


class TrajectoryRecorder:
  """Optional pose recording; finished trials freeze at their terminal pose."""

  def __init__(self):
    self.frames, self.valid, self.failed, self.inputs = [], [], [], []

  def __call__(self, env, alive, done=None):
    frame = env.sim.data.qpos.detach().cpu().numpy().copy()
    mask = alive.cpu().numpy().copy()
    if self.frames:
      frame[~mask] = self.frames[-1][~mask]
    self.frames.append(frame)
    self.valid.append(mask)
    self.failed.append(
      np.zeros_like(mask) if done is None else (alive & done).cpu().numpy().copy()
    )
    self.inputs.append(
      {
        name: env.command_manager.get_command(name).detach().cpu().numpy().copy()
        for name in env.command_manager.active_terms
      }
    )

  def save(self, path: Path, env, trials: int):
    np.savez_compressed(
      path,
      qpos=np.stack(self.frames)[:, :trials],
      valid=np.stack(self.valid)[:, :trials],
      failed=np.stack(self.failed)[:, :trials],
      time_s=np.arange(len(self.frames)) * env.step_dt,
      dt=np.asarray(env.step_dt),
      **{
        f"input_{name}": np.stack([sample[name] for sample in self.inputs])[:, :trials]
        for name in self.inputs[0]
      },
    )


def summarize(episodes):
  """Equal weight per episode, including failures; keep undefined values visible."""
  names = sorted({name for row in episodes for name in row["metrics"]})
  metrics, metrics_p50, metrics_p90, metrics_max, counts = {}, {}, {}, {}, {}
  for name in names:
    values = [row["metrics"].get(name) for row in episodes]
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if finite:
      arr = np.asarray(finite, dtype=np.float64)
      metrics[name] = float(arr.mean())
      metrics_p50[name] = float(np.percentile(arr, 50))
      metrics_p90[name] = float(np.percentile(arr, 90))
      metrics_max[name] = float(arr.max())
    else:
      metrics[name] = None
      metrics_p50[name] = None
      metrics_p90[name] = None
      metrics_max[name] = None
    counts[name] = len(finite)
  terminations = {}
  for row in episodes:
    for name in row["terminations"]:
      terminations[name] = terminations.get(name, 0) + 1
  return {
    "episodes": len(episodes),
    "terminated": sum(row["terminated"] for row in episodes),
    "truncated": sum(row["truncated"] for row in episodes),
    "mean_duration_s": sum(row["duration_s"] for row in episodes) / len(episodes),
    "metrics": metrics,
    "metrics_p50": metrics_p50,
    "metrics_p90": metrics_p90,
    "metrics_max": metrics_max,
    "metric_episode_counts": counts,
    "terminations": terminations,
  }


def run_episodes(env, policy, episodes: int, *, recording_dir: Path | None = None):
  """Run first episodes in batches, avoiding a bias toward short/failed episodes.

  Explicit single-env resets expose the metric manager's public episode log
  before another reset overwrites it. Its mean/max/sum/last reducers stay intact.
  """
  rows, trajectories = [], []
  batch = 0
  max_steps = math.ceil(env.cfg.episode_length_s / env.step_dt)
  with torch.inference_mode():
    while len(rows) < episodes:
      trials = min(env.num_envs, episodes - len(rows))
      alive = torch.arange(env.num_envs, device=env.device) < trials
      obs, _ = env.reset()
      if hasattr(policy, "reset"):
        policy.reset()
      recorder = TrajectoryRecorder() if recording_dir is not None else None
      if recorder is not None:
        recorder(env, alive)
      for step in range(max_steps):
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        # Done buffers can be mutable: retain flags before resetting any env.
        terminated, truncated = terminated.clone(), truncated.clone()
        done = terminated | truncated
        # Enforce the configured horizon even for tasks without a timeout term.
        if step + 1 == max_steps:
          truncated |= alive & ~done
          done |= alive
        if recorder is not None:
          recorder(env, alive, terminated)
        completed = alive & done
        alive &= ~done
        reasons = {
          i: [
            name
            for name in env.termination_manager.active_terms
            if env.termination_manager.get_term(name)[i].item()
          ]
          for i in completed.nonzero(as_tuple=False).flatten().tolist()
        }
        # Reset every done lane: manual-reset envs require this even for lanes
        # whose first episode has already been counted.
        for i in done.nonzero(as_tuple=False).flatten().tolist():
          obs, info = env.reset(env_ids=torch.tensor([i], device=env.device))
          if i not in reasons:
            continue
          rows.append(
            {
              "trial": batch * env.num_envs + i,
              "duration_s": (step + 1) * env.step_dt,
              "terminated": bool(terminated[i]),
              "truncated": bool(truncated[i]),
              "terminations": reasons[i],
              "metrics": {
                name.removeprefix("Episode_Metrics/"): float(value)
                for name, value in info["log"].items()
                if name.startswith("Episode_Metrics/")
              },
            }
          )
        if not alive.any():
          break
      if recorder is not None:
        path = recording_dir / f"batch-{batch}.npz"
        recorder.save(path, env, trials)
        trajectories.append(path.name)
      batch += 1
  return {
    **summarize(rows),
    "trials": sorted(rows, key=lambda row: row["trial"]),
  }, trajectories


def evaluate(
  tasks,
  checkpoints,
  *,
  output: Path,
  num_envs=64,
  episodes=64,
  seeds=(0,),
  cases=(),
  episode_length_s=None,
  record=False,
  device="cuda:0",
  action_noise_std=0.0,
):
  """Evaluate each candidate with task-owned configs and one shared rollout."""
  from colosseum.utils.policy import load_policy
  from colosseum.utils.torch import set_seed

  if len(tasks) != len(checkpoints) or not tasks:
    raise ValueError("Supply one checkpoint per task.")
  if num_envs < 1 or episodes < 1 or not seeds or len(set(seeds)) != len(seeds):
    raise ValueError("Use positive num_envs/episodes and distinct evaluation seeds.")
  if episode_length_s is not None and (
    not math.isfinite(episode_length_s) or episode_length_s <= 0
  ):
    raise ValueError("episode_length_s must be finite and positive.")
  paths = [Path(c).resolve(strict=True) for c in checkpoints]
  configs = []
  for task in tasks:
    available = task.evaluation_cases
    unknown = set(cases) - available.keys()
    if unknown:
      raise ValueError(f"Unknown cases for {task.name}: {sorted(unknown)}")
    selected = {
      name: cfg for name, cfg in available.items() if not cases or name in cases
    }
    if not selected:
      raise ValueError(f"Task {task.name} has no evaluation cases.")
    for cfg in selected.values():
      horizon = (
        episode_length_s if episode_length_s is not None else cfg.episode_length_s
      )
      if not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("Evaluation requires a finite, positive episode length.")
    configs.append(selected)
  output.mkdir(parents=True, exist_ok=False)
  report = {
    "schema_version": 2,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "seeds": list(seeds),
    "episodes_per_case_and_seed": episodes,
    "metric_semantics": "Task metric reducers per episode; equal episode weight, including failures. "
    "Undefined values are omitted from means; counts are reported per metric. "
    "Termination flags are task-defined, not necessarily failures.",
    "candidates": [],
  }
  report["action_noise_std"] = action_noise_std
  write_json(output / "results.json", report)
  for index, (task, checkpoint, selected) in enumerate(zip(tasks, paths, configs)):
    folder = output / f"candidate-{index}"
    folder.mkdir()
    candidate = {
      "id": f"candidate-{index}",
      "task": task.name,
      "checkpoint": str(checkpoint),
      "results": [],
      "status": "running",
    }
    report["candidates"].append(candidate)
    try:
      write_json(folder / "policy.json", task.algo_cfg)
      for case_index, (name, source_cfg) in enumerate(selected.items()):
        for seed in seeds:
          set_seed(seed)
          cfg = deepcopy(source_cfg)
          cfg.scene.num_envs = min(num_envs, episodes)
          cfg.seed, cfg.auto_reset = seed, False
          if episode_length_s is not None:
            cfg.episode_length_s = episode_length_s
          run_dir = folder / f"case-{case_index}-seed-{seed}"
          run_dir.mkdir()
          write_json(run_dir / "env.json", cfg)
          env = cfg.class_type(cfg=cfg, device=str(device), render_mode=None)
          policy = None
          try:
            policy = load_policy(task, env, device, str(checkpoint))
            if action_noise_std > 0.0:
              deterministic = policy

              def policy(obs, deterministic=deterministic):
                actions = deterministic(obs)
                return actions + torch.randn_like(actions) * action_noise_std
            if record:
              import mujoco

              mujoco.mj_saveModel(env.sim.mj_model, str(run_dir / "model.mjb"))
            # Policy construction may consume randomness. Start rollouts from
            # the selected seed as well as seeding startup events above.
            set_seed(seed)
            env.seed(seed)
            result, trajectories = run_episodes(
              env,
              policy,
              episodes,
              recording_dir=run_dir if record else None,
            )
          finally:
            env.close()
            del policy, env
            gc.collect()
            if torch.cuda.is_available():
              torch.cuda.empty_cache()
          relative = run_dir.relative_to(output)
          candidate["results"].append(
            {
              "case": name,
              "seed": seed,
              **result,
              "config": str(relative / "env.json"),
              **(
                {
                  "model": str(relative / "model.mjb"),
                  "trajectories": [str(relative / path) for path in trajectories],
                }
                if record
                else {}
              ),
            }
          )
          print(
            format_case_progress(candidate["id"], task.name, name, seed, result),
            flush=True,
          )
          write_json(output / "results.json", report)
      candidate["status"] = "complete"
    except Exception as exc:
      candidate["status"], candidate["error"] = "failed", str(exc)
      raise
    finally:
      write_json(output / "results.json", report)
      summary_tmp = output / "summary.md.tmp"
      summary_tmp.write_text(format_report(report))
      summary_tmp.replace(output / "summary.md")
  return report


def main():
  from dataclasses import dataclass

  import colosseum.tasks  # noqa: F401
  from colosseum.config.cli import experiment_cli
  from colosseum.config.types.evaluation import BaseEvaluationConfig
  from colosseum.config.types.task import get_task
  from colosseum.utils.torch import get_device, parse_single_cuda_device

  @dataclass(frozen=True)
  class EvalConfig(BaseEvaluationConfig):
    episodes: int = 64
    """Episodes per case and seed, including terminated episodes."""
    seeds: tuple[int, ...] = ()
    cases: tuple[str, ...] = ()
    list_cases: bool = False
    """Print this task's declared cases and durations without loading a checkpoint."""
    episode_length_s: float | None = None
    record: bool = False
    """Save trajectories and models for optional ghost replay."""
    action_noise_std: float = 0.0
    """Gaussian noise added to the policy's actions (robustness to its own noise)."""
    compare_task: str | None = None
    compare_checkpoint: str | None = None
    output: Path = Path("evaluations") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")

  config = experiment_cli(EvalConfig)
  if config.list_cases:
    for name, cfg in config.task.evaluation_cases.items():
      print(f"{name}: {cfg.episode_length_s:g} s")
    return
  checkpoints = list(config.checkpoints)
  if config.checkpoint:
    checkpoints.insert(0, config.checkpoint)
  if not checkpoints:
    raise ValueError("Supply --checkpoint or --checkpoints.")
  tasks = [config.task] * len(checkpoints)
  if config.compare_task and not config.compare_checkpoint:
    raise ValueError("--compare-task requires --compare-checkpoint.")
  if config.compare_checkpoint:
    tasks.append(get_task(config.compare_task) if config.compare_task else config.task)
    checkpoints.append(config.compare_checkpoint)
  device_id = parse_single_cuda_device(config.cuda)
  if config.use_cuda:
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(device_id)
  report = evaluate(
    tasks,
    checkpoints,
    output=config.output,
    num_envs=config.num_envs,
    episodes=config.episodes,
    seeds=config.seeds or (config.seed,),
    cases=config.cases,
    episode_length_s=config.episode_length_s,
    record=config.record,
    device=get_device(cuda=config.use_cuda, device_id=device_id),
    action_noise_std=config.action_noise_std,
  )
  if config.out:
    config.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(
      config.out,
      {
        **report,
        "artifact_directory": os.path.relpath(config.output, config.out.parent),
      },
    )
  print()
  print(format_report(report))
  print(f"Evaluation saved to {config.output / 'results.json'} and {config.output / 'summary.md'}")


if __name__ == "__main__":
  main()
