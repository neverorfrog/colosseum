"""Inspect a motion set in the browser (viser).

  * ``--stage retargeted`` (default): the retargeted robot, solid, over the human mocap it
    came from as a skeleton, rotated and scaled as its
    retargeter did.
  * ``--stage tracked``: the recorded robot, solid, over the retargeted clip of the same
    name as a translucent robot.

The Set dropdown lists every set of the stage. ``--video`` renders ``--clip`` to mp4
headless, robot only.

Usage:
    pixi run inspect --robot t2 --set lafan
    pixi run inspect --robot t2 --stage tracked --set bones
    pixi run inspect --robot t2 --set lafan --clip walk1_subject5_239_247 --video /tmp/walk.mp4
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
import tyro
from loguru import logger

from colosseum.tools.retarget.prep_lafan import SMPL22_PARENTS
from colosseum.utils import motions, project_root

GHOST_COLOR = (128, 180, 128)
GHOST_OPACITY = 0.4


VIDEO_SIZE = (960, 540)
VIDEO_CAMERA = (3.5, 135.0, -15.0)  # distance, azimuth, elevation


@dataclass
class InspectConfig:
  robot: Literal["t1", "t2"]
  stage: Literal["retargeted", "tracked"] = "retargeted"
  set: str | None = None
  """Set opened first; the Set dropdown lists the others."""
  clip: str | None = None
  """Clip opened first, and the one ``--video`` renders."""
  video: Path | None = None
  """Render ``--clip`` to this mp4 (robot only, headless) instead of opening the viewer."""
  port: int = 8080


def robot_constants(robot: str):
  return importlib.import_module(f"colosseum.robots.{robot}.constants")


def build_model(robot: str) -> mujoco.MjModel:
  """The robot's spec plus a ground plane, so floor contact is visible."""
  spec = robot_constants(robot).get_spec()
  spec.visual.global_.offwidth = max(VIDEO_SIZE[0], spec.visual.global_.offwidth)
  spec.visual.global_.offheight = max(VIDEO_SIZE[1], spec.visual.global_.offheight)
  spec.worldbody.add_geom(
    name="_inspect_floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[20.0, 20.0, 0.05],
    rgba=[0.3, 0.3, 0.35, 1.0],
  )
  return spec.compile()


def load_qpos(robot: str, motion: Path) -> tuple[np.ndarray, float]:
  """The (T, nq) qpos track of a clip: raw OmniRetarget ``qpos`` or a converted npz."""
  data = np.load(motion, allow_pickle=True)
  fps = float(np.asarray(data["fps"]).reshape(-1)[0])
  if "qpos" in data.files:
    return np.asarray(data["qpos"], dtype=np.float64), fps
  constants = robot_constants(robot)
  joint_names = [str(n) for n in data["joint_names"]]
  assert joint_names == constants.JOINT_NAMES, f"npz joint order differs from the {robot} model"
  anchor = [str(n) for n in data["body_names"]].index(constants.BASE_BODY_NAME)
  qpos = np.concatenate(
    [data["body_pos_w"][:, anchor], data["body_quat_w"][:, anchor], data["joint_pos"]], axis=1
  )
  return qpos, fps


def ground(root: np.ndarray) -> np.ndarray:
  """The root's horizontal position, what the camera / displayed scene follows."""
  return np.array([root[0], root[1], 0.0])


def render_video(path: Path, model: mujoco.MjModel, qpos: np.ndarray, fps: float) -> None:
  import imageio

  data = mujoco.MjData(model)
  camera = mujoco.MjvCamera()
  mujoco.mjv_defaultCamera(camera)
  camera.distance, camera.azimuth, camera.elevation = VIDEO_CAMERA
  frames = []
  with mujoco.Renderer(model, height=VIDEO_SIZE[1], width=VIDEO_SIZE[0]) as renderer:
    for frame in qpos:
      data.qpos[:] = frame
      mujoco.mj_forward(model, data)
      camera.lookat[:] = ground(frame[:3])
      renderer.update_scene(data, camera=camera)
      frames.append(renderer.render())
  path.parent.mkdir(parents=True, exist_ok=True)
  imageio.mimwrite(str(path), frames, fps=int(round(fps)))
  logger.info(f"wrote {path} ({len(frames)} frames)")


# How each retargeter maps the human onto the robot. OmniRetarget scales it by
# ROBOT_HEIGHT / human height (holosoma config_types/robot.py) about the origin; SOMA by its
# scaler's human_scale_ratio, and its BVH frame is a quarter turn from load_bvh's.
OMNI_ROBOT_HEIGHT = {"t1": 1.2, "t2": 1.46}
SOMA_SCALERS = {
  "t1": "external/soma-retargeter/soma_retargeter/assets/robotics/booster/t1/configs/"
        "soma_to_booster_t1_scaler_config.json",
  "t2": "src/colosseum/robots/t2/retarget/soma/scaler.json",
}


def source_skeleton(clip: motions.Clip, robot: str):
  """The clip's human mocap as retargeting saw it: ``(joints (T, J, 3), parents, fps,
  quarter_turn, scale)``."""
  from colosseum.tools.retarget import prep_lafan

  path = motions.source(clip)
  if clip.source.startswith("bones-seed/"):  # SOMA retargets the whole BVH
    from colosseum.tools.retarget.bvh import load_bvh

    joints, parents, fps = load_bvh(path)
    scale = json.loads((project_root() / SOMA_SCALERS[robot]).read_text())["human_scale_ratio"]
    # Drop the ground-level Root joint so joint 0 is the pelvis (Hips).
    return joints[:, 1:], tuple(int(p) - 1 for p in parents[1:]), fps, True, scale
  if clip.source.startswith("lafan/"):
    joints, height = prep_lafan.convert(path, clip)
  else:
    from colosseum.tools.retarget import prep_mvnx

    raw, height = prep_mvnx.convert(path, fps=30)
    joints, height = prep_lafan.prepare(raw, 30, clip), clip.height_m or height
  return joints, SMPL22_PARENTS, 30.0, False, OMNI_ROBOT_HEIGHT[robot] / height


def align_skeleton(joints, quarter_turn: bool, scale: float, root_xy: np.ndarray, idx: np.ndarray):
  """Rotate and scale the human as its retargeter did, then shift xy by the mean offset
  between the pelvis and the robot root (frames ``idx`` of the skeleton match ``root_xy``)."""
  rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) if quarter_turn else np.eye(3)

  joints = scale * joints @ rot.T
  shift = np.array([*(root_xy - joints[idx, 0, :2]).mean(axis=0), 0.0])
  return joints + shift


class RobotGhost:
  """Translucent copy of the robot's visual geoms, one mesh per body (as mjlab's ghost)."""

  def __init__(self, server, model: mujoco.MjModel):
    from mjviser.conversions import merge_geoms

    self.model, self.data = model, mujoco.MjData(model)
    by_body: dict[int, list[int]] = {}
    for g in range(model.ngeom):
      body = int(model.geom_bodyid[g])
      if body and not model.geom_contype[g] and not model.geom_conaffinity[g] and model.geom_rgba[g, 3] > 0:
        by_body.setdefault(body, []).append(g)
    self.handles = {}
    for body, geoms in by_body.items():
      mesh = merge_geoms(model, geoms)
      self.handles[body] = server.scene.add_mesh_simple(
        f"/ghost_robot/{body}", mesh.vertices, mesh.faces, color=GHOST_COLOR,
        opacity=GHOST_OPACITY, cast_shadow=False, receive_shadow=False,
      )

  def show(self, qpos: np.ndarray | None, offset: np.ndarray) -> None:
    if qpos is not None:
      self.data.qpos[:] = qpos
      mujoco.mj_kinematics(self.model, self.data)
    for body, handle in self.handles.items():
      handle.visible = qpos is not None
      if qpos is not None:
        handle.position = self.data.xpos[body] - offset
        handle.wxyz = self.data.xquat[body]


def stage_sets(robot: str, stage: str) -> list[str]:
  """Every set with clips of ``stage`` for ``robot``."""
  root = project_root() / "motions" / robot / stage
  return sorted(p.name for p in root.glob("*") if p.is_dir() and any(p.glob("*.npz")))


def run_viser(cfg: InspectConfig, stage: str, model: mujoco.MjModel, sets: list[str], initial: str) -> None:
  import viser
  from mjviser import Viewer

  root = project_root() / "motions" / cfg.robot
  data, display = mujoco.MjData(model), mujoco.MjData(model)
  st: dict = {"dir": None, "clips": [], "qpos": None, "fps": 50.0, "frame": 0,
              "skeleton": None, "ghost_qpos": None, "ghost_fps": 50.0,
              "busy": False}
  server = viser.ViserServer(port=cfg.port)

  set_dd = server.gui.add_dropdown("Set", options=sets, initial_value=initial)
  clip_dd = server.gui.add_dropdown("Clip", options=["-"], initial_value="-")
  frame_slider = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
  prev_btn, next_btn = server.gui.add_button("Prev clip"), server.gui.add_button("Next clip")
  ghost_cb = server.gui.add_checkbox("Show ghost", initial_value=True)
  scale_cb = server.gui.add_checkbox("Scale skeleton to robot", initial_value=True,
                                     visible=stage == "retargeted")
  follow_cb = server.gui.add_checkbox("Follow robot", initial_value=True)
  info = server.gui.add_markdown("")

  bones = server.scene.add_line_segments("/skeleton/bones", np.zeros((1, 2, 3), np.float32),
                                         colors=(30, 144, 255), thickness=0.015)
  points = server.scene.add_point_cloud("/skeleton/joints", np.zeros((1, 3), np.float32),
                                        colors=(255, 220, 40), point_size=0.03)
  robot_ghost = RobotGhost(server, model) if stage == "tracked" else None

  def ghost_index(n: int, frame: int | None = None) -> int:
    frame = st["frame"] if frame is None else frame
    return min(int(round(frame / st["fps"] * st["ghost_fps"])), n - 1)

  def load_skeleton(name: str) -> str:
    meta = st["dir"] / f"{name}.json"
    source = json.loads(meta.read_text()).get("source") if meta.is_file() else None
    if source is not None:
      clip = motions.Clip(**source)
    else:
      return "source unknown (no json provenance): no ghost"
    if not motions.source(clip).is_file():
      return f"source missing: `{clip.source}`"
    joints, parents, fps, quarter_turn, scale = source_skeleton(clip, cfg.robot)
    scale = scale if scale_cb.value else 1.0
    st["ghost_fps"] = fps
    idx = np.array([ghost_index(len(joints), f) for f in range(len(st["qpos"]))])
    joints = align_skeleton(joints, quarter_turn, scale, st["qpos"][:, :2], idx)
    edges = [(p, j) for j, p in enumerate(parents) if p >= 0]
    st["skeleton"] = (joints, edges)
    return f"`{clip.source}` ({len(joints) / fps:.1f}s), skeleton scale {scale:.2f}"

  def load_clip(name: str) -> None:
    st["qpos"], st["fps"] = load_qpos(cfg.robot, st["dir"] / f"{name}.npz")
    assert model.nq == st["qpos"].shape[1], f"model nq {model.nq} != qpos width {st['qpos'].shape[1]}"
    model.opt.timestep = 1.0 / st["fps"]
    st["frame"], st["skeleton"], st["ghost_qpos"] = 0, None, None
    if stage == "retargeted":
      ghost = load_skeleton(name)
    else:
      ref = root / "retargeted" / set_dd.value / f"{name}.npz"
      if ref.is_file():
        st["ghost_qpos"], st["ghost_fps"] = load_qpos(cfg.robot, ref)
        ghost = f"reference `{ref.relative_to(project_root())}`"
      else:
        ghost = "no retargeted clip of that name: no ghost"
    st["busy"] = True
    frame_slider.max = max(1, len(st["qpos"]) - 1)
    frame_slider.value = 0
    clip_dd.value = name
    st["busy"] = False
    info.content = (
      f"**{name}**, {len(st['qpos'])} frames @ {st['fps']:.0f} Hz "
      f"({len(st['qpos']) / st['fps']:.1f}s)  \nGhost: {ghost}"
    )
    show(0)

  def load_set(value: str, clip: str | None = None) -> None:
    st["dir"] = root / stage / value
    st["clips"] = sorted(p.stem for p in st["dir"].glob("*.npz"))
    refresh_options()
    load_clip(clip if clip in st["clips"] else st["clips"][0])

  def refresh_options() -> None:
    st["busy"] = True
    clip_dd.options = st["clips"]
    st["busy"] = False

  def current() -> str:
    return clip_dd.value

  def show(frame: int) -> None:
    data.qpos[:] = st["qpos"][frame]
    mujoco.mj_forward(model, data)

  def render(scene) -> None:
    offset = ground(data.qpos[:3]) if follow_cb.value else np.zeros(3)
    display.qpos[:] = data.qpos
    display.qpos[:3] -= offset
    mujoco.mj_forward(model, display)
    scene.update_from_mjdata(display)
    skel = st["skeleton"] if ghost_cb.value else None
    bones.visible = points.visible = skel is not None
    if skel is not None:
      joints, edges = skel
      i = ghost_index(len(joints))
      j = joints[i] - offset
      bones.points = np.array([[j[p], j[c]] for p, c in edges], np.float32)
      points.points = j.astype(np.float32)
    if robot_ghost is not None:
      g = st["ghost_qpos"]
      robot_ghost.show(g[ghost_index(len(g))] if g is not None and ghost_cb.value else None, offset)
    st["busy"] = True
    frame_slider.value = st["frame"]
    st["busy"] = False

  def step(_model, _data) -> None:
    st["frame"] = (st["frame"] + 1) % len(st["qpos"])
    show(st["frame"])

  @set_dd.on_update
  def _(_) -> None:
    with viewer._lock:
      load_set(set_dd.value)

  @clip_dd.on_update
  def _(_) -> None:
    if not st["busy"]:
      with viewer._lock:
        load_clip(current())

  @frame_slider.on_update
  def _(_) -> None:
    if not st["busy"]:
      with viewer._lock:
        st["frame"] = min(int(frame_slider.value), len(st["qpos"]) - 1)
        show(st["frame"])

  @scale_cb.on_update
  def _(_) -> None:
    with viewer._lock:
      load_clip(current())

  def jump(delta: int) -> None:
    with viewer._lock:
      load_clip(st["clips"][(st["clips"].index(current()) + delta) % len(st["clips"])])

  prev_btn.on_click(lambda _: jump(-1))
  next_btn.on_click(lambda _: jump(1))

  load_set(initial, cfg.clip)
  viewer = Viewer(model, data, step_fn=step, render_fn=render, server=server)
  logger.info(f"viser on port {cfg.port}: {len(sets)} {stage} set(s) for {cfg.robot}")
  viewer.run()


def main(cfg: InspectConfig) -> None:
  stage = cfg.stage
  root = project_root() / "motions" / cfg.robot
  sets = stage_sets(cfg.robot, stage)
  if cfg.set:
    initial = cfg.set
    assert initial in sets, f"no {stage} clips for {initial}; available: {sets}"
  else:
    assert sets, f"no {stage} motion sets under motions/{cfg.robot}/{stage}/"
    initial = sets[0]
  model = build_model(cfg.robot)
  if cfg.video is not None:
    assert cfg.clip, "--video needs --clip"
    render_video(cfg.video, model, *load_qpos(cfg.robot, root / stage / initial / f"{cfg.clip}.npz"))
    return
  run_viser(cfg, stage, model, sets, initial)


if __name__ == "__main__":
  main(tyro.cli(InspectConfig))
