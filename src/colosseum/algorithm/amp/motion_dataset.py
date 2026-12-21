"""Expert-transition dataset for AMP (Adversarial Motion Priors).

Loads one or more BeyondMimic-format ``.npz`` motion clips and yields
``(state_t, ..., state_{t+K-1})`` windows for the discriminator's "expert" branch.

Three conventions keep expert and env aligned:

  Fix A — joint angles are stored ABSOLUTE in the npz, but mjlab's ``joint_pos_rel``
          emits ``joint_pos - default_joint_pos``. We subtract the robot default here.
  Fix B — base velocities are rotated into the full base frame to match mjlab's
          ``base_lin_vel`` / ``base_ang_vel`` (``root_link_*_vel_b``).
  Fix C — bodies are matched by ``body_names`` recorded in the npz.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from loguru import logger
from mjlab.utils.lab_api.math import quat_apply_inverse


def yaw_from_quat(quat_wxyz: np.ndarray) -> np.ndarray:
  """Yaw angle from wxyz quaternions, shape (T, 4) -> (T,)."""
  w, x, y, z = quat_wxyz.T
  return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def ema(x: np.ndarray, window_s: float, fps: float) -> np.ndarray:
  """Zero-lag bidirectional EMA so velocity labels stay aligned with frames."""
  if window_s <= 0.0:
    return x
  alpha = 1.0 - np.exp(-1.0 / (window_s * fps))
  out = np.empty_like(x)
  acc = x[0].copy()
  for t in range(len(x)):
    acc += alpha * (x[t] - acc)
    out[t] = acc
  acc = out[-1].copy()
  for t in range(len(x) - 1, -1, -1):
    acc += alpha * (out[t] - acc)
    out[t] = acc
  return out


def clip_labels(data: np.lib.npyio.NpzFile, window_s: float, anchor_body: str) -> np.ndarray:
  """Per-frame [vx, vy, wz] in the anchor body's yaw frame."""
  names = [str(n) for n in data["body_names"]]
  trunk = names.index(anchor_body)
  fps = float(np.asarray(data["fps"]).ravel()[0])

  lin_w = data["body_lin_vel_w"][:, trunk]
  ang_w = data["body_ang_vel_w"][:, trunk]
  yaw = yaw_from_quat(data["body_quat_w"][:, trunk])

  cos_y, sin_y = np.cos(yaw), np.sin(yaw)
  vx = cos_y * lin_w[:, 0] + sin_y * lin_w[:, 1]
  vy = -sin_y * lin_w[:, 0] + cos_y * lin_w[:, 1]
  return ema(np.stack([vx, vy, ang_w[:, 2]], axis=1), window_s, fps)


class AmpMotionDataset:
  """Holds expert AMP windows and samples random minibatches per clip variant."""

  def __init__(
    self,
    motion_files: list[str],
    default_joint_pos: torch.Tensor,
    device: torch.device | str,
    anchor_body: str = "Trunk",
    joint_ids: list[int] | None = None,
    mirror: bool = False,
    mirror_indices: Sequence[int] = (),
    mirror_signs: Sequence[float] = (),
    terms: Sequence[str] | None = None,
    key_bodies: Sequence[str] = (),
    velocity_ranges: Sequence[tuple[float, float]] | None = None,
    label_window_s: float = 0.2,
    min_motion: tuple[float, float] | None = None,
    history_steps: int = 2,
    history_stride: int = 1,
  ) -> None:
    self.device = torch.device(device)
    self._default_joint_pos = default_joint_pos.to(self.device).reshape(1, -1)
    self._anchor_body = anchor_body
    self._joint_ids = joint_ids
    self._mirror = mirror
    self._mirror_indices = list(mirror_indices)
    self._mirror_signs_full = list(mirror_signs)
    assert not mirror or self._mirror_indices, "mirror needs mirror_indices/signs"

    if terms is None:
      terms = ("joint_pos", "joint_vel", "base_lin_vel", "base_ang_vel")
    self._terms = tuple(terms)
    known = {"joint_pos", "joint_vel", "projected_gravity", "base_ang_vel", "base_lin_vel", "body_pos"}
    assert set(self._terms) <= known, f"unknown AMP terms {set(self._terms) - known}"
    self._key_bodies = tuple(key_bodies)
    assert "body_pos" not in self._terms or self._key_bodies, "body_pos needs key_bodies"

    def swap(n: str) -> str:
      if n.startswith("left_"):
        return "right_" + n[5:]
      if n.startswith("right_"):
        return "left_" + n[6:]
      return n

    self._key_perm = [self._key_bodies.index(swap(b)) for b in self._key_bodies]

    assert history_steps >= 2, "an AMP sample needs at least 2 frames"
    self.history_steps = history_steps
    self.history_stride = history_stride
    self.label_window_s = label_window_s
    states: list[torch.Tensor] = []
    windows: list[torch.Tensor] = []
    offset = 0

    if velocity_ranges is not None:
      lo = torch.tensor([r[0] for r in velocity_ranges], device=self.device)
      hi = torch.tensor([r[1] for r in velocity_ranges], device=self.device)
    frames_total = frames_kept = 0

    paths: list[Path] = []
    for f in map(Path, motion_files):
      paths += sorted(f.glob("*.npz")) if f.is_dir() else [f]
    assert paths, f"no motion clips found in {motion_files}"

    span = (history_steps - 1) * history_stride + 1
    for path in paths:
      data = np.load(path, allow_pickle=True)
      labels: torch.Tensor | None = None
      if velocity_ranges is not None or min_motion is not None:
        labels = torch.tensor(
          clip_labels(data, label_window_s, self._anchor_body), dtype=torch.float32, device=self.device
        )
      for mirrored in (False, True) if mirror else (False,):
        state = self._build_states(data, mirrored)
        states.append(state)

        t_len = state.shape[0]
        keep = torch.ones(t_len, dtype=torch.bool, device=self.device)
        if velocity_ranges is not None:
          assert labels is not None
          c = labels * torch.tensor([1.0, -1.0, -1.0], device=self.device) if mirrored else labels
          keep = ((c >= lo) & (c <= hi)).all(dim=1)
        if min_motion is not None:
          assert labels is not None
          keep = keep & ((labels[:, :2].norm(dim=1) >= min_motion[0]) | (labels[:, 2].abs() >= min_motion[1]))
        frames_total += t_len
        frames_kept += int(keep.sum())
        if t_len >= span:
          ok = keep.unfold(0, span, 1).all(dim=1)
          t = torch.nonzero(ok, as_tuple=False).flatten()
          windows.append(offset + t[:, None] + history_stride * torch.arange(history_steps, device=self.device))
        offset += t_len
    self.num_clips = len(paths)
    if velocity_ranges is not None or min_motion is not None:
      logger.info(
        f"AMP expert set: kept {frames_kept}/{frames_total} frames "
        f"({frames_kept / max(frames_total, 1):.0%})"
        + (f" inside velocity ranges {list(velocity_ranges)}" if velocity_ranges is not None else "")
        + (f", moving above {min_motion}" if min_motion is not None else "")
      )

    self.states = torch.cat(states, dim=0)
    self.windows = torch.cat(windows, dim=0)
    self.observation_dim = self.states.shape[-1]

    window_counts = torch.tensor(
      [w.shape[0] for w in windows], device=self.device, dtype=torch.float32
    )
    clip_ids = torch.repeat_interleave(
      torch.arange(len(windows), device=self.device), window_counts.long()
    )
    self.window_weights = 1.0 / window_counts[clip_ids]

    if mirror:
      signs = torch.tensor(self._mirror_signs_full, device=self.device)
      q0 = self._default_joint_pos[0]
      assert torch.allclose(q0[self._mirror_indices] * signs, q0, atol=1e-5), (
        "default_joint_pos is not left-right symmetric"
      )
      ids = joint_ids if joint_ids is not None else list(range(len(self._mirror_indices)))
      col = {j: i for i, j in enumerate(ids)}
      self._mirror_cols = torch.tensor(
        [col[self._mirror_indices[j]] for j in ids], device=self.device
      )
      self._mirror_signs = signs[ids]

  def term_columns(self, term: str) -> slice:
    """Columns of ``term`` in an AMP state."""
    nj = len(self._joint_ids) if self._joint_ids is not None else self._default_joint_pos.shape[1]
    sizes = {"joint_pos": nj, "joint_vel": nj, "body_pos": 3 * len(self._key_bodies)}
    i = 0
    for t in self._terms:
      n = sizes.get(t, 3)
      if t == term:
        return slice(i, i + n)
      i += n
    raise KeyError(term)

  def mirror_states(self, x: torch.Tensor) -> torch.Tensor:
    """Left-right mirror AMP states ``(..., D)`` laid out as ``self._terms``."""
    polar = torch.tensor([1.0, -1.0, 1.0], device=x.device)
    axial = torch.tensor([-1.0, 1.0, -1.0], device=x.device)
    n_joints = self._mirror_cols.shape[0]
    out, i = [], 0
    for term in self._terms:
      if term in ("joint_pos", "joint_vel"):
        out.append(x[..., i : i + n_joints][..., self._mirror_cols] * self._mirror_signs)
        i += n_joints
      elif term in ("base_lin_vel", "projected_gravity"):
        out.append(x[..., i : i + 3] * polar)
        i += 3
      elif term == "base_ang_vel":
        out.append(x[..., i : i + 3] * axial)
        i += 3
      elif term == "body_pos":
        n = 3 * len(self._key_bodies)
        out.append((x[..., i : i + n].unflatten(-1, (-1, 3))[..., self._key_perm, :] * polar).flatten(-2))
        i += n
    assert i == x.shape[-1]
    return torch.cat(out, dim=-1)

  def _build_states(self, data, mirrored: bool = False) -> torch.Tensor:
    """Assemble the per-frame AMP state from one clip, optionally mirrored."""
    body_names = [str(n) for n in data["body_names"]]
    anchor_idx = body_names.index(self._anchor_body)

    def t(key: str) -> torch.Tensor:
      return torch.tensor(data[key], dtype=torch.float32, device=self.device)

    joint_pos = t("joint_pos")
    joint_vel = t("joint_vel")
    if mirrored:
      signs = torch.tensor(self._mirror_signs_full, device=self.device)
      joint_pos = joint_pos[:, self._mirror_indices] * signs
      joint_vel = joint_vel[:, self._mirror_indices] * signs
    joint_pos = joint_pos - self._default_joint_pos

    if self._joint_ids is not None:
      joint_pos = joint_pos[:, self._joint_ids]
      joint_vel = joint_vel[:, self._joint_ids]

    features = {"joint_pos": joint_pos, "joint_vel": joint_vel}

    anchor_quat_w = t("body_quat_w")[:, anchor_idx]
    polar = torch.tensor([1.0, -1.0, 1.0], device=self.device)
    axial = torch.tensor([-1.0, 1.0, -1.0], device=self.device)

    def base(v_w: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
      v_b = quat_apply_inverse(anchor_quat_w, v_w)
      return v_b * flip if mirrored else v_b

    if "base_lin_vel" in self._terms:
      features["base_lin_vel"] = base(t("body_lin_vel_w")[:, anchor_idx], polar)
    if "base_ang_vel" in self._terms:
      features["base_ang_vel"] = base(t("body_ang_vel_w")[:, anchor_idx], axial)
    if "projected_gravity" in self._terms:
      g = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand_as(anchor_quat_w[:, :3])
      features["projected_gravity"] = base(g, polar)
    if "body_pos" in self._terms:
      pos_w = t("body_pos_w")
      rel = [base(pos_w[:, body_names.index(b)] - pos_w[:, anchor_idx], polar) for b in self._key_bodies]
      if mirrored:
        rel = [rel[j] for j in self._key_perm]
      features["body_pos"] = torch.cat(rel, dim=-1)

    return torch.cat([features[k] for k in self._terms], dim=-1)

  def window_generator(
    self, num_mini_batches: int, mini_batch_size: int
  ) -> Iterator[torch.Tensor]:
    """Yield ``num_mini_batches`` random ``(mini_batch_size, K, D)`` expert windows."""
    for _ in range(num_mini_batches):
      idx = torch.multinomial(self.window_weights, mini_batch_size, replacement=True)
      yield self.states[self.windows[idx]]
