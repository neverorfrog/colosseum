"""Viser view of the retargeting scene, drawn from its MuJoCo model (holosoma draws a URDF).

The playback controls are adapted from holosoma_retargeting's ``src/viser_utils.py``
(github.com/amazon-far/holosoma, Apache-2.0).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import mujoco
import numpy as np
import trimesh
import viser

COLLISION_GROUP = 3


def _geom_mesh(model: mujoco.MjModel, g: int) -> trimesh.Trimesh | None:
  """Geom-frame mesh of a geom; None for planes."""
  t, size = model.geom_type[g], model.geom_size[g]
  if t == mujoco.mjtGeom.mjGEOM_MESH:
    m = model.geom_dataid[g]
    v0, nv = model.mesh_vertadr[m], model.mesh_vertnum[m]
    f0, nf = model.mesh_faceadr[m], model.mesh_facenum[m]
    return trimesh.Trimesh(model.mesh_vert[v0 : v0 + nv], model.mesh_face[f0 : f0 + nf], process=False)
  if t == mujoco.mjtGeom.mjGEOM_BOX:
    return trimesh.creation.box(extents=2 * size)
  if t == mujoco.mjtGeom.mjGEOM_SPHERE:
    return trimesh.creation.icosphere(subdivisions=2, radius=size[0])
  if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
    return trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=[16, 16])
  if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
    return trimesh.creation.cylinder(radius=size[0], height=2 * size[1])
  return None


class SceneView:
  """One viser frame per body with its geoms; ``show(qpos)`` poses every body. Collision
  geoms (group 3) start hidden behind a checkbox."""

  def __init__(self, server: viser.ViserServer, model: mujoco.MjModel):
    self.server, self.model = server, model
    self.data = mujoco.MjData(model)
    self.frames: dict[int, viser.FrameHandle] = {}
    collision = []
    for g in range(model.ngeom):
      mesh = _geom_mesh(model, g)
      if mesh is None:
        continue
      b = int(model.geom_bodyid[g])
      if b not in self.frames:
        self.frames[b] = server.scene.add_frame(f"/world/body{b}", show_axes=False)
      rgba = model.geom_rgba[g]
      handle = server.scene.add_mesh_simple(
        f"/world/body{b}/geom{g}",
        vertices=mesh.vertices.astype(np.float32),
        faces=mesh.faces.astype(np.int32),
        color=tuple(int(255 * c) for c in rgba[:3]),
        opacity=float(rgba[3]),
        position=model.geom_pos[g],
        wxyz=model.geom_quat[g],
      )
      if model.geom_group[g] == COLLISION_GROUP:
        handle.visible = False
        collision.append(handle)
    server.scene.add_grid("/world/grid", width=8, height=8, position=(0.0, 0.0, 0.0))
    with server.gui.add_folder("Visibility"):
      checkbox = server.gui.add_checkbox("Show collision geoms", False)

    @checkbox.on_update
    def _(_) -> None:
      for handle in collision:
        handle.visible = checkbox.value

  def show(self, qpos: np.ndarray) -> None:
    self.data.qpos[:] = qpos
    mujoco.mj_kinematics(self.model, self.data)
    for b, frame in self.frames.items():
      frame.position = self.data.xpos[b]
      frame.wxyz = self.data.xquat[b]


def _quat_normalize(q: np.ndarray) -> np.ndarray:
  q = np.asarray(q, float)
  n = float(np.linalg.norm(q))
  return q if n == 0.0 else q / n


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
  q0 = _quat_normalize(q0)
  q1 = _quat_normalize(q1)
  dot = float(np.dot(q0, q1))
  if dot < 0.0:
    q1 = -q1
    dot = -dot
  if dot > 0.9995:
    return _quat_normalize(q0 + u * (q1 - q0))
  theta = np.arccos(np.clip(dot, -1.0, 1.0))
  return (np.sin((1.0 - u) * theta) * q0 + np.sin(u * theta) * q1) / np.sin(theta)


def create_motion_control_sliders(
  server: viser.ViserServer,
  render: Callable[[np.ndarray], None],
  motion_sequence: np.ndarray,
  *,
  robot_dof: int,
  has_object: bool = False,
  initial_fps: int = 30,
  initial_interp_mult: int = 2,
  loop: bool = True,
) -> None:
  """Frame slider, play/pause and a background player that slerps between qpos frames
  ([0:3] base pos, [3:7] base quat, joints, and the object's [-7:-4] pos, [-4:] quat)."""
  qpos = motion_sequence
  n_frames = int(qpos.shape[0])
  if n_frames == 0:
    raise ValueError("motion_sequence is empty.")

  with server.gui.add_folder("Playback"):
    frame_slider = server.gui.add_slider("Frame", min=0, max=max(0, n_frames - 1), step=1, initial_value=0)
    play_btn = server.gui.add_button("Play / Pause")
    fps_in = server.gui.add_number("FPS", initial_value=int(initial_fps), min=1, max=240, step=1)
  with server.gui.add_folder("Smoothing"):
    interp_mult_in = server.gui.add_number(
      "Visual FPS multiplier", initial_value=int(initial_interp_mult), min=1, max=8, step=1
    )

  def _interp_frame(i0: int, i1: int, u: float) -> np.ndarray:
    q0, q1 = qpos[i0], qpos[i1]
    out = q0.copy()
    out[0:3] = (1.0 - u) * q0[0:3] + u * q1[0:3]
    out[3:7] = _slerp(q0[3:7], q1[3:7], u)
    out[7 : 7 + robot_dof] = (1.0 - u) * q0[7 : 7 + robot_dof] + u * q1[7 : 7 + robot_dof]
    if has_object:
      out[-7:-4] = (1.0 - u) * q0[-7:-4] + u * q1[-7:-4]
      out[-4:] = _slerp(q0[-4:], q1[-4:], u)
    return out

  playing = {"flag": False}
  tick = {"next": time.perf_counter()}
  cursor = {"f": float(frame_slider.value)}
  programmatic = {"flag": False}

  @play_btn.on_click
  def _(_evt) -> None:
    playing["flag"] = not playing["flag"]
    tick["next"] = time.perf_counter()
    cursor["f"] = float(frame_slider.value)

  @fps_in.on_update
  def _(_evt) -> None:
    tick["next"] = time.perf_counter()

  @interp_mult_in.on_update
  def _(_evt) -> None:
    tick["next"] = time.perf_counter()

  @frame_slider.on_update
  def _(_evt) -> None:
    # A user scrub pauses, so the player does not overwrite it.
    if not programmatic["flag"]:
      playing["flag"] = False
      tick["next"] = time.perf_counter()
      frame = int(np.clip(frame_slider.value, 0, n_frames - 1))
      render(qpos[frame])
      cursor["f"] = float(frame)

  def _player_loop() -> None:
    if n_frames <= 1:
      return
    while True:
      if not playing["flag"]:
        time.sleep(0.02)
        continue
      now = time.perf_counter()
      mult = max(1, int(interp_mult_in.value))
      if now < tick["next"]:
        time.sleep(min(0.002, max(0.0, tick["next"] - now)))
        continue
      f = cursor["f"] + 1.0 / mult
      f = f % n_frames if loop else min(f, float(n_frames - 1))
      cursor["f"] = f
      k0 = int(np.floor(f))
      k1 = (k0 + 1) % n_frames if loop else min(k0 + 1, n_frames - 1)
      render(_interp_frame(k0, k1, float(f - k0)))
      programmatic["flag"] = True
      frame_slider.value = k0  # type: ignore[misc]
      programmatic["flag"] = False
      tick["next"] = now + 1.0 / (max(1, int(fps_in.value)) * mult)

  threading.Thread(target=_player_loop, daemon=True).start()
  render(qpos[0])
