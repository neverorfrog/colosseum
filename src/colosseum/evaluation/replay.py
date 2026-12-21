"""Replay evaluation trajectories with an independent policy rendered as a ghost."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import mujoco
import numpy as np
import tyro


@dataclass
class ReplayConfig:
  evaluation: Path
  """Evaluation directory or results.json."""
  case: str | None = None
  scenario: str | None = None
  """Legacy alias for --case."""
  batch: int = 0
  seed: int | None = None
  candidates: tuple[int, int] = (0, 1)
  trial: int = 0
  viewer: Literal["native", "viser"] = "viser"
  port: int = 8080
  align_roots: bool = False
  """Align ghost x/y and yaw to the main robot; preserve height and posture."""
  speed: float = 1.0
  video: Path | None = None
  width: int = 1280
  height: int = 720


def align_root(qpos, reference):
  """Display-only alignment; never used by the evaluation metrics."""
  qpos = qpos.copy()
  qpos[:2] = reference[:2]

  def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

  angle = yaw(reference[3:7]) - yaw(qpos[3:7])
  rotation = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
  quat = np.empty(4)
  mujoco.mju_mulQuat(quat, rotation, qpos[3:7])
  qpos[3:7] = quat
  return qpos


class ComparisonReplay:
  def __init__(self, cfg: ReplayConfig):
    path = cfg.evaluation
    if path.is_dir():
      path = path / "results.json"
    self.report = json.loads(path.read_text())
    self.cfg = cfg
    root = path.parent / self.report.get("artifact_directory", ".")
    candidates = self.report["candidates"]
    if min(cfg.candidates) < 0 or max(cfg.candidates) >= len(candidates):
      raise ValueError("Select two existing candidate indices with --candidates.")
    selected = [candidates[i] for i in cfg.candidates]
    results = [
      [r for r in c["results"] if "trajectory" in r or r.get("trajectories")]
      for c in selected
    ]
    if any(not rows for rows in results):
      raise ValueError("Replay requires recorded trajectories; evaluate with --record.")

    def case_name(row):
      return row.get("case", row.get("scenario"))

    selection = cfg.case or cfg.scenario
    shared = {(case_name(r), r["seed"]) for r in results[0]} & {
      (case_name(r), r["seed"]) for r in results[1]
    }
    matches = sorted(
      (s, seed)
      for s, seed in shared
      if (selection is None or s == selection)
      and (cfg.seed is None or seed == cfg.seed)
    )
    if not matches:
      raise ValueError("No shared recorded scenario/seed matches the selection.")
    self.scenario, self.seed = matches[0]
    self.labels = [
      f"{c['id']} {c['task']} ({Path(c['checkpoint']).name})" for c in selected
    ]
    self.metrics = []
    self.tracks = []
    self.failures = []
    self.times = np.empty(0, dtype=float)
    self.inputs = []
    models = []
    timeline_dt = None
    for candidate, rows in zip(selected, results):
      row = next(
        r for r in rows if (case_name(r), r["seed"]) == (self.scenario, self.seed)
      )
      self.metrics.append(row["metrics"])
      paths = row.get("trajectories", [row.get("trajectory")])
      if cfg.batch < 0 or cfg.batch >= len(paths):
        raise ValueError("--batch is outside the recorded batch range.")
      models.append(row.get("model", candidate.get("model")))
      with np.load(root / paths[cfg.batch], allow_pickle=False) as track:
        if cfg.trial < 0 or cfg.trial >= track["qpos"].shape[1]:
          raise ValueError("--trial is outside the recorded trial range.")
        times = track["time_s"]
        dt = float(track["dt"]) if "dt" in track else float(times[1] - times[0])
        if (
          timeline_dt is not None and not np.isclose(timeline_dt, dt, atol=1e-8, rtol=0)
        ) or (not np.allclose(times, np.arange(len(times)) * dt, atol=1e-8, rtol=0)):
          raise ValueError(
            "Recorded timelines differ; these trajectories cannot be overlaid."
          )
        timeline_dt = dt
        if times.size > self.times.size:
          self.times = times.copy()
        self.tracks.append(track["qpos"][:, cfg.trial].copy())
        self.failures.append(track["failed"][:, cfg.trial].copy())
        self.inputs.append(
          {
            key.removeprefix("input_"): (
              track[key][:, cfg.trial].copy()
              if track[key].ndim >= 3
              else track[key].copy()
            )
            for key in track.files
            if key.startswith("input_")
          }
        )

    # Episodes can end at different times. Hold the terminal pose of the shorter
    # recording while preserving the shared control timestep.
    def extend(values):
      return np.concatenate(
        [values, np.repeat(values[-1:], len(self.times) - len(values), axis=0)]
      )

    self.tracks = [extend(track) for track in self.tracks]
    self.failures = [extend(failure) for failure in self.failures]
    self.inputs = [
      {key: extend(value) for key, value in inputs.items()} for inputs in self.inputs
    ]
    self.models = [
      mujoco.MjModel.from_binary_path(str(root / model)) for model in models
    ]
    for model, track in zip(self.models, self.tracks):
      if (
        model.nq != track.shape[1]
        or model.njnt == 0
        or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
      ):
        raise ValueError(
          "Replay requires a matching model with the robot's free root first."
        )
    ghost = self.models[1]
    for i in range(ghost.ngeom):
      if (
        ghost.geom_bodyid[i] == 0 or ghost.geom_contype[i] or ghost.geom_conaffinity[i]
      ):
        ghost.geom_rgba[i, 3] = 0
      else:
        ghost.geom_rgba[i] = [0.25, 0.7, 1.0, 0.4]
    self.data = mujoco.MjData(self.models[0])
    self.frame = 0

  @property
  def dt(self):
    return float(self.times[1] - self.times[0])

  def poses(self, frame, centered=False):
    main, ghost = (track[frame].copy() for track in self.tracks)
    if self.cfg.align_roots:
      ghost = align_root(ghost, main)
    if centered:
      offset = main[:2].copy()
      main[:2] -= offset
      ghost[:2] -= offset
    return main, ghost

  def show(self, frame, visualizer, *, centered=False):
    main, ghost = self.poses(frame, centered)
    self.data.qpos[:] = main
    mujoco.mj_forward(self.models[0], self.data)
    visualizer.add_ghost_mesh(ghost, self.models[1], alpha=0.4, label=self.labels[1])

  def status(self, frame):
    states = [
      "TERMINATED (frozen)" if failure[: frame + 1].any() else "running"
      for failure in self.failures
    ]
    return (
      f"{self.scenario}, seed {self.seed}, trial {self.cfg.trial}, "
      f"t={self.times[frame]:.2f}s\n\n"
      f"Solid: {self.labels[0]} — {states[0]}\n\n"
      f"Ghost: {self.labels[1]} — {states[1]}"
    )


def run_viser(replay: ComparisonReplay):
  import viser
  from mjlab.viewer.viser.scene import MjlabViserScene

  server = viser.ViserServer(port=replay.cfg.port)
  scene = MjlabViserScene(server, replay.models[0], num_envs=1)
  scene.debug_visualization_enabled = True
  scene.env_idx = 0
  playing = server.gui.add_checkbox("Play", initial_value=True)
  speed = server.gui.add_slider(
    "Speed", min=0.1, max=3.0, step=0.1, initial_value=replay.cfg.speed
  )
  frame = server.gui.add_slider(
    "Frame", min=0, max=len(replay.times) - 1, step=1, initial_value=0
  )
  align = server.gui.add_checkbox(
    "Align roots (display only)", initial_value=replay.cfg.align_roots
  )
  status = server.gui.add_markdown("")
  server.gui.add_markdown(
    "Motion metrics below are conditional on surviving the scenario."
  )
  for label, metrics in zip(replay.labels, replay.metrics):
    server.gui.add_markdown(
      f"**{label}**\n\n```json\n{json.dumps(metrics, indent=2)}\n```"
    )
  delta = {
    name: value - replay.metrics[0][name]
    for name, value in replay.metrics[1].items()
    if isinstance(value, (int, float))
    and isinstance(replay.metrics[0].get(name), (int, float))
  }
  server.gui.add_markdown(
    f"**Ghost minus solid**\n\n```json\n{json.dumps(delta, indent=2)}\n```"
  )
  print(f"Evaluation replay: http://localhost:{replay.cfg.port}", flush=True)
  try:
    while True:
      start = time.monotonic()
      replay.cfg.align_roots = align.value
      current = int(frame.value)
      with server.atomic():
        scene.clear()
        replay.show(current, scene, centered=True)
        scene.update_from_mjdata(replay.data)
        status.content = replay.status(current)
      time.sleep(max(0.001, replay.dt / speed.value - (time.monotonic() - start)))
      if playing.value:
        frame.value = (int(frame.value) + 1) % len(replay.times)
  except KeyboardInterrupt:
    pass
  finally:
    server.stop()


def run_native(replay: ComparisonReplay):
  import mujoco.viewer
  from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer

  playing = [True]

  def key(keycode):
    if keycode == 32:
      playing[0] = not playing[0]

  with mujoco.viewer.launch_passive(
    replay.models[0], replay.data, key_callback=key
  ) as viewer:
    viewer.cam.distance, viewer.cam.elevation = 3.0, -15.0
    visualizer = MujocoNativeDebugVisualizer(
      viewer.user_scn, replay.models[1], env_idx=0
    )
    print("Space: pause/resume. Cyan ghost is the second candidate.")
    while viewer.is_running():
      start = time.monotonic()
      with viewer.lock():
        viewer.user_scn.ngeom = 0
        replay.show(replay.frame, visualizer)
        viewer.cam.lookat[:] = [*replay.data.qpos[:2], 0.6]
      viewer.sync()
      time.sleep(max(0.001, replay.dt / replay.cfg.speed - (time.monotonic() - start)))
      if playing[0]:
        replay.frame = (replay.frame + 1) % len(replay.times)


def render_video(replay: ComparisonReplay):
  import imageio.v2 as imageio
  from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer

  cfg = replay.cfg
  assert cfg.video is not None
  model = replay.models[0]
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, cfg.width)
  model.vis.global_.offheight = max(model.vis.global_.offheight, cfg.height)
  camera = mujoco.MjvCamera()
  mujoco.mjv_defaultCamera(camera)
  camera.distance, camera.elevation = 3.0, -15.0
  cfg.video.parent.mkdir(parents=True, exist_ok=True)
  with (
    mujoco.Renderer(model, height=cfg.height, width=cfg.width) as renderer,
    imageio.get_writer(str(cfg.video), fps=1 / replay.dt) as writer,
  ):
    visualizer = MujocoNativeDebugVisualizer(
      renderer.scene, replay.models[1], env_idx=0
    )
    for frame in range(len(replay.times)):
      main, ghost = replay.poses(frame)
      replay.data.qpos[:] = main
      mujoco.mj_forward(model, replay.data)
      camera.lookat[:] = [*main[:2], 0.6]
      renderer.update_scene(replay.data, camera=camera)
      visualizer.add_ghost_mesh(ghost, replay.models[1])
      cast(Any, writer).append_data(renderer.render())


def main():
  cfg = tyro.cli(ReplayConfig)
  if cfg.speed <= 0:
    raise ValueError("--speed must be positive.")
  replay = ComparisonReplay(cfg)
  print(replay.status(0))
  if cfg.video:
    render_video(replay)
  elif cfg.viewer == "viser":
    run_viser(replay)
  else:
    run_native(replay)


if __name__ == "__main__":
  main()
