"""Headless showcase video recorder: a task's ``showcase`` rolls out a checkpoint and renders
it with ``render_frames``.

Can be run standalone for any task that defines ``showcase``:
  MUJOCO_GL=egl pixi run python -m colosseum.utils.showcase_video \\
    --task t2-locomotion --checkpoint path/to/model.pt --out showcase.mp4

Or attached asynchronously to ``train.py`` via ``AsyncShowcaseRecorder`` so each
saved checkpoint renders in a background subprocess and overwrites a single
W&B video artifact (``<run_id>-showcase:latest``) without blocking training.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import subprocess
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import imageio

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from loguru import logger
from PIL import Image, ImageDraw

VIDEO_WIDTH = 640
VIDEO_HEIGHT = 368  # multiple of 16 for clean H.264 encoding
RENDER_STRIDE = 2  # 50 Hz sim -> 25 fps video
KEEP_VIDEOS = 3

_WORKER_MODEL: mujoco.MjModel | None = None
_WORKER_DATA: mujoco.MjData | None = None
_WORKER_RENDERER: mujoco.Renderer | None = None
_WORKER_TITLE: str = ""


def _init_worker(task_name: str, title: str, lp_threads: int, terrain_kind: str | None = None) -> None:
  global _WORKER_MODEL, _WORKER_DATA, _WORKER_RENDERER, _WORKER_TITLE
  os.environ.setdefault("MUJOCO_GL", "egl")
  os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
  os.environ["LP_NUM_THREADS"] = str(lp_threads)
  import colosseum.tasks  # noqa: F401
  from dataclasses import replace
  from mjlab.scene import Scene

  from colosseum.config.types.task import get_task
  from colosseum.tasks.locomotion.evaluation import rough_terrain_cfg

  task = get_task(task_name)
  scfg = task.play_env_cfg.scene
  if terrain_kind is not None:
    scfg = replace(scfg, terrain=rough_terrain_cfg(terrain_kind, num_rows=1, num_cols=1))
  scfg.num_envs = 1
  _WORKER_MODEL = Scene(scfg, device="cpu").compile()
  _WORKER_MODEL.vis.global_.offwidth = max(_WORKER_MODEL.vis.global_.offwidth, VIDEO_WIDTH)
  _WORKER_MODEL.vis.global_.offheight = max(_WORKER_MODEL.vis.global_.offheight, VIDEO_HEIGHT)
  _WORKER_DATA = mujoco.MjData(_WORKER_MODEL)
  _WORKER_RENDERER = mujoco.Renderer(_WORKER_MODEL, height=VIDEO_HEIGHT, width=VIDEO_WIDTH)
  _WORKER_TITLE = title


def _render_chunk(
  items: list[tuple[np.ndarray, np.ndarray, str, str]],
) -> list[np.ndarray]:
  assert _WORKER_MODEL is not None and _WORKER_DATA is not None and _WORKER_RENDERER is not None
  camera = mujoco.MjvCamera()
  mujoco.mjv_defaultCamera(camera)
  camera.distance = 2.6
  camera.elevation = -12.0
  out: list[np.ndarray] = []
  for qpos, mocap_pos, header, subline in items:
    _WORKER_DATA.qpos[:] = qpos
    _WORKER_DATA.mocap_pos[:] = mocap_pos
    mujoco.mj_forward(_WORKER_MODEL, _WORKER_DATA)
    root_pos = qpos[:3]
    w, x, y, z = qpos[3:7]
    yaw_deg = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    camera.lookat[:] = [root_pos[0], root_pos[1], float(root_pos[2]) - 0.10]
    camera.azimuth = yaw_deg + 135.0
    _WORKER_RENDERER.update_scene(_WORKER_DATA, camera=camera)
    _WORKER_RENDERER.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    _WORKER_RENDERER.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    rgb = _WORKER_RENDERER.render()
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([(0, 0), (VIDEO_WIDTH, 48)], fill=(0, 0, 0, 175))
    draw.text((10, 6), f"{_WORKER_TITLE}  |  {header}", fill=(255, 255, 255, 255))
    draw.text((10, 26), subline, fill=(180, 235, 255, 255))
    out.append(np.asarray(img))
  return out


def render_frames(
  task_name: str,
  records: list[tuple[np.ndarray, np.ndarray, str, str]],
  title: str,
  *,
  num_workers: int = 6,
  lp_threads: int = 4,
  terrain_kind: str | None = None,
) -> list[np.ndarray]:
  """Render (qpos, mocap_pos, header, subline) states of ``task_name``'s play scene (on a
  ``rough_terrain_cfg`` patch with ``terrain_kind``) on CPU workers."""
  chunk_size = math.ceil(len(records) / max(1, num_workers))
  chunks = [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]
  frames: list[np.ndarray] = []
  ctx = mp.get_context("spawn")
  with ProcessPoolExecutor(
    max_workers=num_workers,
    mp_context=ctx,
    initializer=_init_worker,
    initargs=(task_name, title, lp_threads, terrain_kind),
  ) as ex:
    for part in ex.map(_render_chunk, chunks):
      frames.extend(part)
  return frames


def write_video(frames: list[np.ndarray], fps: int, out_path: Path) -> Path:
  """Write ``frames`` as an MP4 atomically."""
  out_path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
  imageio.mimwrite(str(tmp_path), frames, fps=fps, macro_block_size=16)
  os.replace(tmp_path, out_path)
  return out_path


class AsyncShowcaseRecorder:
  """Non-blocking checkpoint showcase recorder that overwrites a single W&B video artifact."""

  def __init__(self, task_name: str, run_dir: Path, device: str = "cpu") -> None:
    self.task_name = task_name
    self.run_dir = run_dir
    self.device = device
    self.video_path = run_dir / "showcase_latest.mp4"
    self.log_path = run_dir / "showcase_video.log"
    self._proc: subprocess.Popen | None = None
    self._log_file: Any = None
    self._pending_step: int = 0

  def maybe_launch(self, ckpt_path: Path, step: int) -> None:
    """Spawn a background render if no render is already in progress."""
    if self._proc is not None and self._proc.poll() is None:
      return
    self._close_log()
    self._pending_step = step
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env.pop("MUJOCO_EGL_DEVICE_ID", None)
    env.setdefault("LP_NUM_THREADS", "4")
    cmd = [
      sys.executable,
      "-m",
      "colosseum.utils.showcase_video",
      "--task",
      self.task_name,
      "--checkpoint",
      str(ckpt_path),
      "--out",
      str(self.video_path),
      "--step",
      str(step),
      "--device",
      self.device,
    ]
    self._log_file = open(self.log_path, "ab")
    self._proc = subprocess.Popen(cmd, env=env, stdout=self._log_file, stderr=subprocess.STDOUT)

  def poll_and_upload(self, wandb_run: Any, *, wait_prune: bool = False) -> None:
    """If the background render finished, upload and overwrite the W&B video artifact."""
    if self._proc is None:
      return
    rc = self._proc.poll()
    if rc is None:
      return
    self._proc = None
    self._close_log()
    if rc != 0 or not self.video_path.exists():
      logger.warning(f"Showcase video worker exited with code {rc} (see {self.log_path})")
      return
    self._upload_overwrite(wandb_run, self._pending_step, wait_prune=wait_prune)

  def finish(self, wandb_run: Any, final_ckpt: Path | None = None, step: int = 0, interrupted: bool = False) -> None:
    """Upload any finished render, or render final_ckpt synchronously before W&B teardown."""
    if interrupted:
      if self._proc is not None and self._proc.poll() is None:
        self._proc.terminate()
      self.poll_and_upload(wandb_run, wait_prune=True)
      self._close_log()
      return

    # Normal completion: cancel any stale mid-run render and record final.pt.
    if self._proc is not None and self._proc.poll() is None:
      self._proc.terminate()
      try:
        self._proc.wait(timeout=5)
      except subprocess.TimeoutExpired:
        self._proc.kill()
    self._proc = None
    self._close_log()

    if final_ckpt is not None and final_ckpt.exists():
      self.maybe_launch(final_ckpt, step)
      if self._proc is not None:
        self._proc.wait()
        self.poll_and_upload(wandb_run, wait_prune=True)

  def _upload_overwrite(self, wandb_run: Any, step: int, *, wait_prune: bool = False) -> None:
    import wandb

    art_name = f"{wandb_run.id}-showcase"
    try:
      art = wandb.Artifact(
        name=art_name,
        type="video",
        description=f"Latest showcase video for {wandb_run.name} (step {step:,}).",
        metadata={"step": step, "task": self.task_name},
      )
      art.add_file(str(self.video_path), name="showcase_latest.mp4")
      logged = wandb_run.log_artifact(art, aliases=["latest"])
      wandb_run.log(
        {"eval/showcase_video": wandb.Video(str(self.video_path), format="mp4")},
        commit=wait_prune,
      )
      logger.info(f"Uploaded showcase video to W&B: {art_name}:latest (step {step:,})")

      def _prune_old() -> None:
        try:
          logged.wait()
          api = wandb.Api()
          for ver in api.artifact_versions("video", f"{wandb_run.entity}/{wandb_run.project}/{art_name}"):
            if "latest" not in ver.aliases:
              ver.delete()
          # wandb.Video stores one media file per log: keep the newest KEEP_VIDEOS, locally and on W&B.
          prefix = "media/videos/eval/showcase_video_"
          by_step = lambda name: int(Path(name).stem.split("_")[2])  # noqa: E731
          for f in sorted(Path(wandb_run.dir).glob(f"{prefix}*.mp4"), key=lambda p: by_step(p.name))[:-KEEP_VIDEOS]:
            f.unlink(missing_ok=True)
          remote = [f for f in api.run(wandb_run.path).files() if f.name.startswith(prefix)]
          for f in sorted(remote, key=lambda f: by_step(f.name))[:-KEEP_VIDEOS]:
            f.delete()
        except Exception:
          pass

      if wait_prune:
        _prune_old()
      else:
        threading.Thread(target=_prune_old, daemon=True).start()
    except Exception as e:
      logger.warning(f"Failed to upload showcase video artifact: {e}")

  def _close_log(self) -> None:
    if self._log_file is not None:
      try:
        self._log_file.close()
      except Exception:
        pass
      self._log_file = None


def main() -> None:
  parser = argparse.ArgumentParser(description="Record a task's showcase video.")
  parser.add_argument("--task", required=True)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--step", type=int, default=None)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument("--lp-threads", type=int, default=4)
  parser.add_argument("--terrain", choices=("flat", "rough"), default="flat")
  args = parser.parse_args()
  import colosseum.tasks  # noqa: F401
  from colosseum.config.types.task import get_task

  showcase = get_task(args.task).showcase
  if showcase is None:
    raise ValueError(f"Task '{args.task}' defines no showcase.")
  showcase(
    args.task,
    args.checkpoint,
    args.out,
    step=args.step,
    device=args.device,
    num_workers=args.workers,
    lp_threads=args.lp_threads,
    **({"terrain": args.terrain} if args.terrain != "flat" else {}),
  )


if __name__ == "__main__":
  main()
