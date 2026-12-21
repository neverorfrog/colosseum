"""Locomotion event terms."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import apply_body_impulse
from mjlab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

from colosseum.algorithm.amp.motion_dataset import clip_labels
from colosseum.utils.motions import clip_foot_contact, selection


def clip_gait_phase(contact: np.ndarray, fps: float, max_stride_s: float = 2.0) -> np.ndarray:
  """One foot's GaitPhaseCommand phase at every clip frame, from its (T,) contact
  (``clip_foot_contact``): 0 at mid-swing (halfway from lift-off to touchdown), advancing
  linearly by 2 pi to the next mid-swing. nan outside two mid-swings or across a stride
  longer than ``max_stride_s`` (standing)."""
  c = contact
  lift = np.nonzero(c[:-1] & ~c[1:])[0] + 1
  land = np.nonzero(~c[:-1] & c[1:])[0] + 1
  mids = [(a + land[land > a][0]) / 2 for a in lift if (land > a).any()]
  phase = np.full(len(contact), np.nan)
  for m0, m1 in zip(mids[:-1], mids[1:]):
    if (m1 - m0) / fps > max_stride_s:
      continue
    t = np.arange(int(np.ceil(m0)), int(np.ceil(m1)))
    phase[t] = (2 * np.pi * (t - m0) / (m1 - m0) + np.pi) % (2 * np.pi) - np.pi
  return phase


class reset_from_motion(ManagerTermBase):
  """Reference state initialization (RSI): reset to a random frame of motion clips.

  With probability ``probability`` an env starts from a random clip frame -- joint
  positions and velocities, root height, root roll/pitch and root velocities --
  instead of the default pose, so the policy meets the mocap's states (bent knees,
  arm poses, mid-stride) from the first iteration. The frame is rotated by a random
  yaw and placed at the env origin plus ``xy_range``. With ``mirror`` the bank also
  holds every frame reflected about the sagittal plane, by the robot's joint mirror
  map ``mirror_indices`` / ``mirror_signs`` (its ``mdp/symmetry.py`` tables).

  With ``command_name``, only frames whose velocity label is inside that command's
  current ranges plus ``velocity_margin`` are used, so the curriculum also opens up
  the start states. Envs keep their default reset while no frame qualifies. With
  ``min_motion`` ``(planar speed m/s, |yaw rate| rad/s)`` frames below both are not used.

  With ``phase_command_name`` (a GaitPhaseCommand) the gait clock of an env started
  from a clip frame starts at that frame's left-foot phase (``clip_gait_phase`` on the
  geometry contact of ``foot_geoms`` (left, right) in ``spec_fn``'s model),
  so clock and stride agree from the first step.

  Put it after the default reset events: it overwrites the envs it selects.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset = env.scene[p.get("asset_cfg", SceneEntityCfg("robot")).name]
    root_body = asset.body_names[0]
    dev = env.device

    q, qd, quat, lin, ang, z, labels = [], [], [], [], [], [], []
    phase_l, phase_r = [], []
    for path in map(Path, selection(p["motions"])):
      d = np.load(path)
      assert list(d["joint_names"]) == list(asset.joint_names), f"{path.name}: joint order"
      ri = list(d["body_names"]).index(root_body)
      q.append(d["joint_pos"])
      qd.append(d["joint_vel"])
      quat.append(d["body_quat_w"][:, ri])
      lin.append(d["body_lin_vel_w"][:, ri])
      ang.append(d["body_ang_vel_w"][:, ri])
      z.append(d["body_pos_w"][:, ri, 2])
      labels.append(clip_labels(d, 0.2, p.get("anchor_body", root_body)))
      if p.get("phase_command_name"):
        fps = float(np.asarray(d["fps"]).ravel()[0])
        contact = clip_foot_contact(str(path), p["spec_fn"], p["foot_geoms"])
        phase_l.append(clip_gait_phase(contact[:, 0], fps))
        phase_r.append(clip_gait_phase(contact[:, 1], fps))

    def t(x):
      return torch.tensor(np.concatenate(x), dtype=torch.float32, device=dev)

    q, qd, quat, lin, ang, z, labels = map(t, (q, qd, quat, lin, ang, z, labels))
    if p.get("mirror", True):
      assert p.get("mirror_indices"), "mirror needs mirror_indices/signs"
      signs = torch.tensor(p["mirror_signs"], device=dev)
      polar = torch.tensor([1.0, -1.0, 1.0], device=dev)  # y flips
      axial = torch.tensor([-1.0, 1.0, -1.0], device=dev)  # roll/yaw rates flip
      q = torch.cat([q, q[:, p["mirror_indices"]] * signs])
      qd = torch.cat([qd, qd[:, p["mirror_indices"]] * signs])
      # Reflection y -> -y of a rotation: (w, x, y, z) -> (w, -x, y, -z).
      quat = torch.cat([quat, quat * torch.tensor([1.0, -1.0, 1.0, -1.0], device=dev)])
      lin, ang, z = torch.cat([lin, lin * polar]), torch.cat([ang, ang * axial]), torch.cat([z, z])
      labels = torch.cat([labels, labels * torch.tensor([1.0, -1.0, -1.0], device=dev)])
    self._q, self._qd, self._quat, self._lin, self._ang, self._z = q, qd, quat, lin, ang, z
    self._labels = labels
    m = p.get("min_motion")
    self._moving = None if m is None else (labels[:, :2].norm(dim=1) >= m[0]) | (labels[:, 2].abs() >= m[1])
    if p.get("phase_command_name"):
      # A mirrored frame's left foot is the clip's right foot.
      phase_l, phase_r = t(phase_l), t(phase_r)
      self._phase_l = torch.cat([phase_l, phase_r]) if p.get("mirror", True) else phase_l

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    motions: Path,
    probability: float = 0.5,
    mirror: bool = True,
    mirror_indices: Sequence[int] = (),
    mirror_signs: Sequence[float] = (),
    xy_range: float = 0.5,
    height_offset: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str | None = None,
    velocity_margin: tuple[float, float, float] = (0.1, 0.1, 0.2),
    anchor_body: str | None = None,
    phase_command_name: str | None = None,
    spec_fn=None,
    foot_geoms: tuple = (),
    min_motion: tuple[float, float] | None = None,
  ) -> None:
    del motions, mirror, mirror_indices, mirror_signs, anchor_body, spec_fn, foot_geoms, min_motion  # consumed in __init__
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids[torch.rand(len(env_ids), device=env.device) < probability]
    n = len(env_ids)
    if n == 0:
      return
    asset = env.scene[asset_cfg.name]
    keep = torch.ones(len(self._q), dtype=torch.bool, device=env.device)
    if self._moving is not None:
      keep &= self._moving
    if command_name is not None:
      r = env.command_manager.get_term(command_name).cfg.ranges
      limits = torch.tensor((r.lin_vel_x, r.lin_vel_y, r.ang_vel_z), device=env.device)
      margin = torch.tensor(velocity_margin, device=env.device)
      keep &= ((self._labels >= limits[:, 0] - margin) & (self._labels <= limits[:, 1] + margin)).all(dim=1)
    eligible = keep.nonzero().squeeze(1)
    if len(eligible) == 0:
      return
    f = eligible[torch.randint(0, len(eligible), (n,), device=env.device)]

    yaw = torch.empty(n, device=env.device).uniform_(-torch.pi, torch.pi)
    zero = torch.zeros(n, device=env.device)
    q_yaw = quat_from_euler_xyz(zero, zero, yaw)
    pos = env.scene.env_origins[env_ids].clone()
    pos[:, :2] += torch.empty(n, 2, device=env.device).uniform_(-xy_range, xy_range)
    pos[:, 2] += self._z[f] + height_offset

    pose = torch.cat([pos, quat_mul(q_yaw, self._quat[f])], dim=-1)
    vel = torch.cat([quat_apply(q_yaw, self._lin[f]), quat_apply(q_yaw, self._ang[f])], dim=-1)
    asset.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    asset.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
    asset.write_joint_state_to_sim(self._q[f], self._qd[f], env_ids=env_ids)
    if phase_command_name is not None:
      env.command_manager.get_term(phase_command_name).set_reset_phase(env_ids, self._phase_l[f])


class counted_body_impulse(apply_body_impulse):
  """``apply_body_impulse`` that counts pushes started (``pushes``) and keeps each
  env's last step under a push (``last_active``), for push_force_curriculum_adaptive."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._env = env
    self.pushes = 0
    self.last_active = torch.full((env.num_envs,), -(10**9), device=env.device, dtype=torch.long)

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, **params) -> None:
    was_active = self._active.clone()
    super().__call__(env, env_ids, **params)
    self.pushes += int((self._active & ~was_active).sum())
    self.last_active[self._active] = env.common_step_counter
