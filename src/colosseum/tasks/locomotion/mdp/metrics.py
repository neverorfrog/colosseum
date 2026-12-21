"""Locomotion metric terms: gait, posture and per-speed-band diagnostics."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers import ManagerTermBase
from mjlab.managers.manager_base import ManagerTermBaseCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


class action_peak(ManagerTermBase):
  """Per-episode running max of the peak action magnitude. Use reduce="last".

  Answers the only question that decides whether an action clip is worth adding:
  how large do the policy's targets get, and where. Two spaces, selected by
  ``scaled``:

  - ``scaled=False`` (raw): ``max_j |raw_action_j|`` -- the normalized network
    output, the space a clip on the raw action would live in. A converged
    Gaussian actor sits within a few units; this shows how far it ranges.
  - ``scaled=True`` (rad): ``max_j |scale_j * raw_action_j|`` -- the target's
    deviation from the default pose in radians. This is the physically
    meaningful number and the one that sizes an mjlab-native
    ``JointPositionActionCfg.clip`` (which clamps the processed target, in rad).

  A running episode max rather than a strike-frame latch: the largest action is
  emitted a substep before any contact resolves, so the peak is captured
  wherever in the episode it occurs (for a kick, that is the strike).

  Reads the action term directly, so the raw/scaled quantities come from the
  same source the dynamics use -- for a residual policy, ``raw_action`` is the
  combined (base+residual) output routed to that term.

  ``joint_names`` (tuple of regexes) restricts the max to a subset of the action
  vector, matched against the term's ``target_names`` (joint order of the action
  dim). Omit for the whole vector. This localizes *which* group saturates -- the
  aggregate max says a joint is past the saturation line but not whether it is a
  load-bearing leg joint or an unpenalized upper-body joint parked in the
  gradient dead zone.

  ``use_policy_mean``: during training the action reaching the env is *sampled*
  (mean + sigma*eps), so a running max over it carries a ~3.8*sigma exploration
  pedestal the robot never sees -- it runs the deterministic mean. With this set,
  the metric reads the policy mean that PPO stashes on the env
  (``env.policy_action_mean``) each step, giving the deployment-relevant peak.
  Falls back to ``raw_action`` when the stash is absent (deterministic play/eval,
  where ``raw_action`` already *is* the mean), so the same term reads correctly
  in both modes.
  """

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self.action_term = cfg.params.get("action_term", "joint_pos")
    self.scaled = bool(cfg.params.get("scaled", False))
    self.joint_names = cfg.params.get("joint_names", None)
    self.use_policy_mean = bool(cfg.params.get("use_policy_mean", False))
    self.peak = torch.zeros(self.num_envs, device=self.device)
    self._idx: torch.Tensor | slice | None = None  # resolved lazily (needs term)

  def reset(self, env_ids: torch.Tensor | slice | None) -> None:
    self.peak[env_ids] = 0.0

  def _resolve_idx(self, term) -> None:
    if self._idx is not None:
      return
    if self.joint_names is None:
      self._idx = slice(None)
      return
    import re

    ids = [
      k
      for k, name in enumerate(term.target_names)
      if any(re.fullmatch(p, name) for p in self.joint_names)
    ]
    assert ids, f"action_peak: no action joints match {self.joint_names}"
    self._idx = torch.tensor(ids, device=self.device, dtype=torch.long)

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    term = env.action_manager.get_term(self.action_term)
    self._resolve_idx(term)
    source = term.raw_action
    if self.use_policy_mean:
      mean = getattr(env, "policy_action_mean", None)
      if mean is not None:
        # Only valid when the term's dims are the full action vector (true here:
        # head_perturb is 0-dim, so policy_action_mean == joint_pos raw_action).
        assert mean.shape[-1] == term.raw_action.shape[-1], (
          f"action_peak(use_policy_mean): policy_action_mean width {mean.shape[-1]}"
          f" != action term '{self.action_term}' dim {term.raw_action.shape[-1]};"
          " another action term is present -- slice the mean to this term's dims."
        )
        source = mean
    dev = source * term.scale if self.scaled else source
    cur = dev[:, self._idx].abs().max(dim=-1).values
    self.peak = torch.maximum(self.peak, cur)
    return self.peak


class base_rp_rate_rms(ManagerTermBase):
  """Per-episode RMS of trunk roll/pitch angular velocity (rad/s) after ``settle_s``. Use reduce="last"."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self.sum_sq = torch.zeros(env.num_envs, device=self.device)
    self.count = torch.zeros(env.num_envs, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.sum_sq[ids] = 0.0
    self.count[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    settle_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    active = (env.episode_length_buf.float() * env.step_dt >= settle_s).float()
    rp_sq = asset.data.root_link_ang_vel_b[:, :2].square().mean(dim=-1)
    self.sum_sq += rp_sq * active
    self.count += active
    return torch.sqrt(self.sum_sq / self.count.clamp(min=1.0))


def base_rp_rate_spikes(
  env: ManagerBasedRlEnv,
  threshold: float = 1.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Roll/pitch angular-rate spikes above ``threshold`` rad/s, scaled to spikes/min for reduce="mean"."""
  asset: Entity = env.scene[asset_cfg.name]
  exceed = (asset.data.root_link_ang_vel_b[:, :2].norm(dim=-1) > threshold).float()
  return exceed * (60.0 / env.step_dt)


class arm_swing_stats(ManagerTermBase):
  """Per-episode shoulder-pitch std, peak-to-peak swing, and L/R asymmetry (deg) after ``settle_s``. Use reduce="last"."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    left = [i for i, n in enumerate(asset.joint_names) if "left" in n.lower() and "shoulder" in n.lower() and "pitch" in n.lower()]
    right = [i for i, n in enumerate(asset.joint_names) if "right" in n.lower() and "shoulder" in n.lower() and "pitch" in n.lower()]
    self.joint_ids = [left[0], right[0]] if left and right else None
    n = env.num_envs
    self.sum = torch.zeros((n, 2), device=self.device)
    self.sum_sq = torch.zeros((n, 2), device=self.device)
    self.min_val = torch.full((n, 2), float("inf"), device=self.device)
    self.max_val = torch.full((n, 2), float("-inf"), device=self.device)
    self.count = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.sum[ids] = 0.0
    self.sum_sq[ids] = 0.0
    self.min_val[ids] = float("inf")
    self.max_val[ids] = float("-inf")
    self.count[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    settle_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if self.joint_ids is None:
      return torch.zeros(env.num_envs, device=self.device)
    asset: Entity = env.scene[asset_cfg.name]
    active = env.episode_length_buf.float() * env.step_dt >= settle_s
    q_deg = torch.rad2deg(asset.data.joint_pos[:, self.joint_ids])
    mask = active.unsqueeze(-1)
    self.sum += q_deg * mask
    self.sum_sq += q_deg.square() * mask
    self.min_val = torch.where(mask, torch.minimum(self.min_val, q_deg), self.min_val)
    self.max_val = torch.where(mask, torch.maximum(self.max_val, q_deg), self.max_val)
    self.count += active.float()
    valid = self.count > 0
    if kind == "shoulder_pitch_std_deg":
      n = self.count.clamp(min=1.0).unsqueeze(-1)
      mean = self.sum / n
      var = (self.sum_sq / n - mean.square()).clamp(min=0.0)
      out = torch.sqrt(var).mean(dim=-1)
    elif kind == "shoulder_pitch_p2p_deg":
      span = torch.where(valid.unsqueeze(-1), self.max_val - self.min_val, 0.0)
      out = span.mean(dim=-1)
    elif kind == "shoulder_pitch_asym_deg":
      span = torch.where(valid.unsqueeze(-1), self.max_val - self.min_val, 0.0)
      out = (span[:, 0] - span[:, 1]).abs()
    else:
      raise ValueError(f"Unknown arm_swing_stats kind: {kind!r}")
    return torch.where(valid, out, 0.0)


class standing_yaw_drift_deg(ManagerTermBase):
  """Absolute root yaw drift (deg) from the pose at ``settle_s``. Use reduce="last"."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self.yaw0 = torch.zeros(env.num_envs, device=self.device)
    self.has_ref = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.yaw0[ids] = 0.0
    self.has_ref[ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    settle_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    w, x, y, z = asset.data.root_link_quat_w.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    ready = env.episode_length_buf.float() * env.step_dt >= settle_s
    capture = ready & ~self.has_ref
    self.yaw0 = torch.where(capture, yaw, self.yaw0)
    self.has_ref |= capture
    diff = torch.atan2(torch.sin(yaw - self.yaw0), torch.cos(yaw - self.yaw0))
    return torch.where(self.has_ref, torch.rad2deg(diff.abs()), 0.0)


def _quat_roll_pitch_deg(quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Roll and pitch (deg) from wxyz world quaternion (+pitch = forward lean)."""
  w, qx, qy, qz = quat_w.unbind(-1)
  gx = -2.0 * (qx * qz - w * qy)
  gy = -2.0 * (qy * qz + w * qx)
  gz = -(1.0 - 2.0 * (qx * qx + qy * qy))
  roll = torch.rad2deg(torch.atan2(-gy, -gz))
  pitch = torch.rad2deg(torch.atan2(gx, -gz))
  return roll, pitch


def _find_lr_joints(
  joint_names: list[str] | tuple[str, ...], *tokens: str
) -> list[int] | None:
  left = [
    i
    for i, n in enumerate(joint_names)
    if "left" in n.lower() and all(t in n.lower() for t in tokens)
  ]
  right = [
    i
    for i, n in enumerate(joint_names)
    if "right" in n.lower() and all(t in n.lower() for t in tokens)
  ]
  return [left[0], right[0]] if left and right else None


class trunk_tilt_rms_deg(ManagerTermBase):
  """Per-episode centered RMS (std) of trunk roll or pitch angle (deg) after ``settle_s``. Use reduce="last"."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self.sum = torch.zeros(env.num_envs, device=self.device)
    self.sum_sq = torch.zeros(env.num_envs, device=self.device)
    self.count = torch.zeros(env.num_envs, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.sum[ids] = 0.0
    self.sum_sq[ids] = 0.0
    self.count[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    settle_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    active = (env.episode_length_buf.float() * env.step_dt >= settle_s).float()
    roll, pitch = _quat_roll_pitch_deg(asset.data.root_link_quat_w)
    if kind == "roll":
      x = roll
    elif kind == "pitch":
      x = pitch
    else:
      raise ValueError(f"Unknown trunk_tilt_rms_deg kind: {kind!r}")
    self.sum += x * active
    self.sum_sq += x.square() * active
    self.count += active
    n = self.count.clamp(min=1.0)
    mean = self.sum / n
    var = (self.sum_sq / n - mean.square()).clamp(min=0.0)
    return torch.where(self.count > 0, torch.sqrt(var), 0.0)


class gait_step_stats(ManagerTermBase):
  """Per-episode cadence (touchdowns/s, both feet) and stance knee angle (deg) after ``settle_s``. Use reduce="last"."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    self.knee_ids = _find_lr_joints(asset.joint_names, "knee", "pitch")
    self.has_sensor = p.get("sensor_name", "feet_ground_contact") in env.scene.sensors
    n = env.num_envs
    self.num = torch.zeros(n, device=self.device)
    self.den = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.num[ids] = 0.0
    self.den[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    sensor_name: str = "feet_ground_contact",
    settle_s: float = 1.0,
    min_air_time: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if not self.has_sensor:
      return torch.zeros(env.num_envs, device=self.device)
    sensor: ContactSensor = env.scene[sensor_name]
    active = env.episode_length_buf.float() * env.step_dt >= settle_s
    if kind == "cadence_hz":
      td = sensor.compute_first_contact(env.step_dt)[:, :2]
      td &= sensor.data.last_air_time[:, :2] >= min_air_time
      self.num += td.float().sum(dim=-1) * active.float()
      self.den += active.float() * env.step_dt
    elif kind == "stance_knee_mean_deg":
      if self.knee_ids is None:
        return torch.zeros(env.num_envs, device=self.device)
      asset: Entity = env.scene[asset_cfg.name]
      knee_deg = torch.rad2deg(asset.data.joint_pos[:, self.knee_ids])
      in_contact = (sensor.data.found[:, :2] > 0).float() * active.float().unsqueeze(-1)
      self.num += (knee_deg * in_contact).sum(dim=-1)
      self.den += in_contact.sum(dim=-1)
    else:
      raise ValueError(f"Unknown gait_step_stats kind: {kind!r}")
    return torch.where(self.den > 0, self.num / self.den.clamp(min=1e-6), 0.0)


class arm_posture_stats(ManagerTermBase):
  """Per-episode arm abduction (deg from hanging down) and elbow bend (mean & p2p deg) after ``settle_s``. Use reduce="last"."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    if p["kind"] == "abduction_deg":
      self.joint_ids = _find_lr_joints(asset.joint_names, "shoulder", "roll")
    else:
      self.joint_ids = _find_lr_joints(asset.joint_names, "elbow", "yaw")
    n = env.num_envs
    self.sum = torch.zeros((n, 2), device=self.device)
    self.min_val = torch.full((n, 2), float("inf"), device=self.device)
    self.max_val = torch.full((n, 2), float("-inf"), device=self.device)
    self.count = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.sum[ids] = 0.0
    self.min_val[ids] = float("inf")
    self.max_val[ids] = float("-inf")
    self.count[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    settle_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if self.joint_ids is None:
      return torch.zeros(env.num_envs, device=self.device)
    asset: Entity = env.scene[asset_cfg.name]
    active = env.episode_length_buf.float() * env.step_dt >= settle_s
    q_deg = torch.rad2deg(asset.data.joint_pos[:, self.joint_ids]).abs()
    val = 90.0 - q_deg if kind == "abduction_deg" else q_deg
    mask = active.unsqueeze(-1)
    self.sum += val * mask
    self.min_val = torch.where(mask, torch.minimum(self.min_val, val), self.min_val)
    self.max_val = torch.where(mask, torch.maximum(self.max_val, val), self.max_val)
    self.count += active.float()
    valid = self.count > 0
    if kind in ("abduction_deg", "elbow_bend_mean_deg"):
      out = (self.sum / self.count.clamp(min=1.0).unsqueeze(-1)).mean(dim=-1)
    elif kind == "elbow_bend_p2p_deg":
      span = torch.where(valid.unsqueeze(-1), self.max_val - self.min_val, 0.0)
      out = span.mean(dim=-1)
    else:
      raise ValueError(f"Unknown arm_posture_stats kind: {kind!r}")
    return torch.where(valid, out, 0.0)


def _find_body_idx(body_names: list[str] | tuple[str, ...], *candidates: str) -> int | None:
  lower = [b.lower() for b in body_names]
  for cand in candidates:
    if cand.lower() in lower:
      return lower.index(cand.lower())
  return None


def _find_joint_idx(joint_names: list[str] | tuple[str, ...], *candidates: str) -> int | None:
  lower = [j.lower() for j in joint_names]
  for cand in candidates:
    if cand.lower() in lower:
      return lower.index(cand.lower())
  return None


def _foot_site_ids(asset: Entity) -> list[int] | None:
  if "left_foot" in asset.site_names and "right_foot" in asset.site_names:
    return [asset.site_names.index("left_foot"), asset.site_names.index("right_foot")]
  return None


def _foot_body_ids(asset: Entity) -> list[int] | None:
  left = _find_body_idx(asset.body_names, "left_ankle_roll_link", "left_foot_link")
  right = _find_body_idx(asset.body_names, "right_ankle_roll_link", "right_foot_link")
  return [left, right] if left is not None and right is not None else None


class gait_regularity_stats(ManagerTermBase):
  """Per-episode step regularity and double-support stall metrics after ``settle_s``. Use reduce="last".

  ``kind``:
    - ``isi_cv``: coefficient of variation (std/mean) of consecutive inter-step intervals.
    - ``step_len_cv``: CV of alternating step lengths along heading.
    - ``ds_pause_max_s``: longest continuous double-support stretch (s) after ``settle_s``.
    - ``step_alternation``: fraction of consecutive touchdowns made by the opposite foot.
  """

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    self.foot_site_ids = _foot_site_ids(asset)
    self.has_sensor = p.get("sensor_name", "feet_ground_contact") in env.scene.sensors
    n = env.num_envs
    self.last_td_t = torch.zeros(n, device=self.device)
    self.last_td_foot = torch.full((n,), -1, dtype=torch.long, device=self.device)
    self.isi_sum = torch.zeros(n, device=self.device)
    self.isi_sq = torch.zeros(n, device=self.device)
    self.isi_n = torch.zeros(n, device=self.device)
    self.sl_sum = torch.zeros(n, device=self.device)
    self.sl_sq = torch.zeros(n, device=self.device)
    self.sl_n = torch.zeros(n, device=self.device)
    self.alt_hits = torch.zeros(n, device=self.device)
    self.cur_ds = torch.zeros(n, device=self.device)
    self.max_ds = torch.zeros(n, device=self.device)
    self.active_steps = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.last_td_t[ids] = 0.0
    self.last_td_foot[ids] = -1
    self.isi_sum[ids] = 0.0
    self.isi_sq[ids] = 0.0
    self.isi_n[ids] = 0.0
    self.sl_sum[ids] = 0.0
    self.sl_sq[ids] = 0.0
    self.sl_n[ids] = 0.0
    self.alt_hits[ids] = 0.0
    self.cur_ds[ids] = 0.0
    self.max_ds[ids] = 0.0
    self.active_steps[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    sensor_name: str = "feet_ground_contact",
    settle_s: float = 1.5,
    min_air_time: float = 0.06,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    nan = torch.full((env.num_envs,), float("nan"), device=self.device)
    if not self.has_sensor:
      return nan
    sensor: ContactSensor = env.scene[sensor_name]
    now = env.episode_length_buf.float() * env.step_dt
    active = now >= settle_s
    self.active_steps += active.float()

    found = sensor.data.found[:, :2] > 0
    ds = active & found[:, 0] & found[:, 1]
    self.cur_ds = torch.where(ds, self.cur_ds + env.step_dt, 0.0)
    self.max_ds = torch.maximum(self.max_ds, self.cur_ds)

    td = sensor.compute_first_contact(env.step_dt)[:, :2]
    td &= sensor.data.last_air_time[:, :2] >= min_air_time
    hit = active & td.any(dim=-1)
    foot = td.long().argmax(dim=-1)
    has_prev = self.last_td_foot >= 0
    isi = now - self.last_td_t
    valid_step = hit & has_prev & (isi >= 0.04)

    self.isi_sum += torch.where(valid_step, isi, 0.0)
    self.isi_sq += torch.where(valid_step, isi.square(), 0.0)
    self.isi_n += valid_step.float()

    alt = valid_step & (foot != self.last_td_foot)
    self.alt_hits += alt.float()

    if self.foot_site_ids is not None:
      data = env.scene[asset_cfg.name].data
      feet = data.site_pos_w[:, self.foot_site_ids, :2]
      h = torch.stack([data.heading_w.cos(), data.heading_w.sin()], dim=-1)
      ahead = ((feet[:, 0] - feet[:, 1]) * h).sum(dim=-1)
      sl = torch.where(foot == 0, ahead, -ahead)
      self.sl_sum += torch.where(alt, sl, 0.0)
      self.sl_sq += torch.where(alt, sl.square(), 0.0)
      self.sl_n += alt.float()

    self.last_td_t = torch.where(hit, now, self.last_td_t)
    self.last_td_foot = torch.where(hit, foot, self.last_td_foot)

    if kind == "isi_cv":
      n = self.isi_n.clamp(min=1.0)
      mean = self.isi_sum / n
      std = torch.sqrt((self.isi_sq / n - mean.square()).clamp(min=0.0))
      return torch.where((self.isi_n >= 2) & (mean > 1e-4), std / mean.clamp(min=1e-4), nan)
    if kind == "step_len_cv":
      n = self.sl_n.clamp(min=1.0)
      mean = self.sl_sum / n
      std = torch.sqrt((self.sl_sq / n - mean.square()).clamp(min=0.0))
      return torch.where(
        (self.sl_n >= 2) & (mean.abs() > 1e-3), std / mean.abs().clamp(min=1e-3), nan
      )
    if kind == "ds_pause_max_s":
      return torch.where(self.active_steps > 0, self.max_ds, nan)
    if kind == "step_alternation":
      return torch.where(self.isi_n >= 1, self.alt_hits / self.isi_n.clamp(min=1.0), nan)
    raise ValueError(f"Unknown gait_regularity_stats kind: {kind!r}")


class rotation_coupling_stats(ManagerTermBase):
  """Trunk-vs-pelvis yaw coupling and waist yaw twist after ``settle_s``. Use reduce="last".

  Active on all commands (including pure rotation where ``|vxy| = 0``).
  """

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    self.waist_yaw_id = _find_joint_idx(asset.joint_names, "waist_yaw_joint", "waist")
    self.pelvis_body_id = _find_body_idx(asset.body_names, "waist_yaw_link", "waist")
    n = env.num_envs
    self.wy_sq = torch.zeros(n, device=self.device)
    self.wy_max = torch.zeros(n, device=self.device)
    self.lag_sq = torch.zeros(n, device=self.device)
    self.count = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.wy_sq[ids] = 0.0
    self.wy_max[ids] = 0.0
    self.lag_sq[ids] = 0.0
    self.count[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    settle_s: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    nan = torch.full((env.num_envs,), float("nan"), device=self.device)
    asset: Entity = env.scene[asset_cfg.name]
    active = (env.episode_length_buf.float() * env.step_dt >= settle_s).float()
    self.count += active
    if self.waist_yaw_id is not None:
      wy_deg = torch.rad2deg(asset.data.joint_pos[:, self.waist_yaw_id])
      self.wy_sq += wy_deg.square() * active
      self.wy_max = torch.maximum(self.wy_max, wy_deg.abs() * active)
    if self.pelvis_body_id is not None:
      trunk_wz = asset.data.root_link_ang_vel_w[:, 2]
      pelvis_wz = asset.data.body_link_ang_vel_w[:, self.pelvis_body_id, 2]
      self.lag_sq += (trunk_wz - pelvis_wz).square() * active
    valid = self.count > 0
    if kind == "waist_yaw_rms_deg":
      if self.waist_yaw_id is None:
        return nan
      return torch.where(valid, torch.sqrt(self.wy_sq / self.count.clamp(min=1.0)), nan)
    if kind == "waist_yaw_max_deg":
      if self.waist_yaw_id is None:
        return nan
      return torch.where(valid, self.wy_max, nan)
    if kind == "pelvis_yaw_lag_rad_s":
      if self.pelvis_body_id is None:
        return nan
      return torch.where(valid, torch.sqrt(self.lag_sq / self.count.clamp(min=1.0)), nan)
    raise ValueError(f"Unknown rotation_coupling_stats kind: {kind!r}")


class arm_hang_stats(ManagerTermBase):
  """Fore-aft arm position relative to torso in trunk heading frame after ``settle_s``. Use reduce="last".

  ``kind``:
    - ``upper_arm_hang_deg``: mean angle from vertical (+ forward, - behind torso).
    - ``wrist_ahead_cm``: mean wrist fore-aft offset from trunk origin (cm; - = behind torso).
  """

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    b = asset.body_names
    l_sh = _find_body_idx(b, "left_shoulder_pitch_link", "AL1")
    r_sh = _find_body_idx(b, "right_shoulder_pitch_link", "AR1")
    l_el = _find_body_idx(b, "left_elbow_yaw_link", "left_hand_link")
    r_el = _find_body_idx(b, "right_elbow_yaw_link", "right_hand_link")
    l_wr = _find_body_idx(b, "left_wrist_yaw_link", "left_hand_link")
    r_wr = _find_body_idx(b, "right_wrist_yaw_link", "right_hand_link")
    self.sh_ids = [l_sh, r_sh] if l_sh is not None and r_sh is not None else None
    self.el_ids = [l_el, r_el] if l_el is not None and r_el is not None else None
    self.wr_ids = [l_wr, r_wr] if l_wr is not None and r_wr is not None else None
    n = env.num_envs
    self.val_sum = torch.zeros(n, device=self.device)
    self.count = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.val_sum[ids] = 0.0
    self.count[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    settle_s: float = 1.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    nan = torch.full((env.num_envs,), float("nan"), device=self.device)
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    active = (env.episode_length_buf.float() * env.step_dt >= settle_s).float()
    cy, sy = d.heading_w.cos(), d.heading_w.sin()

    def to_hx(v: torch.Tensor) -> torch.Tensor:
      return v[..., 0] * cy.unsqueeze(-1) + v[..., 1] * sy.unsqueeze(-1)

    if kind == "upper_arm_hang_deg":
      if self.sh_ids is None or self.el_ids is None:
        return nan
      diff = d.body_link_pos_w[:, self.el_ids] - d.body_link_pos_w[:, self.sh_ids]
      dx = to_hx(diff)
      dz = diff[..., 2]
      val = torch.rad2deg(torch.atan2(dx, -dz)).mean(dim=-1)
    elif kind == "wrist_ahead_cm":
      if self.wr_ids is None:
        return nan
      diff = d.body_link_pos_w[:, self.wr_ids] - d.root_link_pos_w.unsqueeze(1)
      val = to_hx(diff).mean(dim=-1) * 100.0
    else:
      raise ValueError(f"Unknown arm_hang_stats kind: {kind!r}")
    self.val_sum += val * active
    self.count += active
    return torch.where(self.count > 0, self.val_sum / self.count.clamp(min=1.0), nan)


class standing_pose_stats(ManagerTermBase):
  """Standing foot-rotation symmetry and fore-aft foot stagger after ``settle_s``. Use reduce="last"."""

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    self.hip_yaw_ids = _find_lr_joints(asset.joint_names, "hip", "yaw")
    self.foot_site_ids = _foot_site_ids(asset)
    n = env.num_envs
    self.val_sum = torch.zeros(n, device=self.device)
    self.count = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.val_sum[ids] = 0.0
    self.count[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    settle_s: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    nan = torch.full((env.num_envs,), float("nan"), device=self.device)
    asset: Entity = env.scene[asset_cfg.name]
    active = (env.episode_length_buf.float() * env.step_dt >= settle_s).float()
    if kind == "hip_yaw_abs_deg":
      if self.hip_yaw_ids is None:
        return nan
      val = torch.rad2deg(asset.data.joint_pos[:, self.hip_yaw_ids]).abs().mean(dim=-1)
    elif kind == "feet_stagger_m":
      if self.foot_site_ids is None:
        return nan
      feet = asset.data.site_pos_w[:, self.foot_site_ids, :2]
      h = torch.stack([asset.data.heading_w.cos(), asset.data.heading_w.sin()], dim=-1)
      val = ((feet[:, 0] - feet[:, 1]) * h).sum(dim=-1).abs()
    else:
      raise ValueError(f"Unknown standing_pose_stats kind: {kind!r}")
    self.val_sum += val * active
    self.count += active
    return torch.where(self.count > 0, self.val_sum / self.count.clamp(min=1.0), nan)


class start_quality(ManagerTermBase):
  """Stand-to-walk initiation metrics for ramped starts. Use reduce="last".

  ``kind``:
    - ``first_step_s``: delay from ``start_at_s`` to first sustained (>=2-frame) foot liftoff.
    - ``com_ahead_cm``: whole-body CoM excursion past foot midpoint along motion at first liftoff.
    - ``z_drop_cm``: minimum ``base_z - z_stand`` (cm, negative = drop) before first touchdown.
    - ``pitch_delta_peak_deg``: peak ``|pitch - pitch_stand|`` (deg) before first touchdown.
  """

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    self.foot_site_ids = _foot_site_ids(asset)
    self.has_sensor = p.get("sensor_name", "feet_ground_contact") in env.scene.sensors
    body_ids = asset.indexing.body_ids.cpu().numpy()
    masses = torch.tensor(
      env.sim.mj_model.body_mass[body_ids], device=self.device, dtype=torch.float32
    )
    self.mass_weights = masses / masses.sum().clamp(min=1e-6)
    n = env.num_envs
    self.has_base = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.z0 = torch.zeros(n, device=self.device)
    self.pitch0 = torch.zeros(n, device=self.device)
    self.air_streak = torch.zeros(n, dtype=torch.long, device=self.device)
    self.has_lo = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.has_td = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.swing_foot = torch.full((n,), -1, dtype=torch.long, device=self.device)
    self.first_step_s = torch.full((n,), float("nan"), device=self.device)
    self.com_ahead_cm = torch.full((n,), float("nan"), device=self.device)
    self.min_z_drop_cm = torch.zeros(n, device=self.device)
    self.peak_pitch_delta = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.has_base[ids] = False
    self.z0[ids] = 0.0
    self.pitch0[ids] = 0.0
    self.air_streak[ids] = 0
    self.has_lo[ids] = False
    self.has_td[ids] = False
    self.swing_foot[ids] = -1
    self.first_step_s[ids] = float("nan")
    self.com_ahead_cm[ids] = float("nan")
    self.min_z_drop_cm[ids] = 0.0
    self.peak_pitch_delta[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    start_at_s: float = 1.5,
    direction: float = 1.0,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    nan = torch.full((env.num_envs,), float("nan"), device=self.device)
    if not self.has_sensor or self.foot_site_ids is None:
      return nan
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    sensor: ContactSensor = env.scene[sensor_name]
    t = env.episode_length_buf.float() * env.step_dt
    started = t >= start_at_s
    _, pitch = _quat_roll_pitch_deg(d.root_link_quat_w)

    capture = started & ~self.has_base
    self.z0 = torch.where(capture, d.root_link_pos_w[:, 2], self.z0)
    self.pitch0 = torch.where(capture, pitch, self.pitch0)
    self.has_base |= capture

    found = sensor.data.found[:, :2] > 0
    in_air = started & ~(found[:, 0] & found[:, 1])
    self.air_streak = torch.where(in_air, self.air_streak + 1, 0)
    new_lo = started & ~self.has_lo & (self.air_streak >= 2)

    if new_lo.any():
      com_w = (d.body_com_pos_w * self.mass_weights[None, :, None]).sum(dim=1)
      feet_mid = d.site_pos_w[:, self.foot_site_ids, :2].mean(dim=1)
      h = torch.stack([d.heading_w.cos(), d.heading_w.sin()], dim=-1)
      com_ahead = ((com_w[:, :2] - feet_mid) * h).sum(dim=-1) * direction * 100.0
      self.first_step_s = torch.where(
        new_lo, (t - env.step_dt - start_at_s).clamp(min=0.0), self.first_step_s
      )
      self.com_ahead_cm = torch.where(new_lo, com_ahead, self.com_ahead_cm)
      sf = torch.where(~found[:, 0], 0, 1)
      self.swing_foot = torch.where(new_lo, sf, self.swing_foot)
      self.has_lo |= new_lo

    # Track pre-first-touchdown z drop & pitch excursion.
    pre_td = started & self.has_base & ~self.has_td
    z_drop = (d.root_link_pos_w[:, 2] - self.z0) * 100.0
    dpitch = (pitch - self.pitch0).abs()
    self.min_z_drop_cm = torch.where(
      pre_td, torch.minimum(self.min_z_drop_cm, z_drop), self.min_z_drop_cm
    )
    self.peak_pitch_delta = torch.where(
      pre_td, torch.maximum(self.peak_pitch_delta, dpitch), self.peak_pitch_delta
    )

    sf_clamped = self.swing_foot.clamp(min=0)
    sf_contact = found.gather(1, sf_clamped.unsqueeze(-1)).squeeze(-1)
    self.has_td |= self.has_lo & ~new_lo & sf_contact

    if kind == "first_step_s":
      return self.first_step_s
    if kind == "com_ahead_cm":
      return self.com_ahead_cm
    if kind == "z_drop_cm":
      return torch.where(self.has_base, self.min_z_drop_cm, nan)
    if kind == "pitch_delta_peak_deg":
      return torch.where(self.has_base, self.peak_pitch_delta, nan)
    raise ValueError(f"Unknown start_quality kind: {kind!r}")


class stop_quality(ManagerTermBase):
  """Braking and post-stop quality for mid-stride stop eval cases. Use reduce="last".

  Reads per-env ``stop_time_s`` from the ``twist`` command term when present (for
  phase-jittered stops), falling back to ``stop_at_s``.

  ``kind``:
    - ``settle_s``: time after stop until |v_xy| stays below ``vel_tol`` for ``hold_s``.
    - ``min_pitch_deg``: minimum (most lean-back) trunk pitch (deg) in braking window.
    - ``brake_roll_max_deg``: peak |trunk roll| (deg) in braking window.
    - ``waist_roll_max_deg``: peak |waist_roll| (deg) in braking window.
    - ``foot_slip_max``: peak horizontal speed (m/s) of in-contact feet in braking window.
    - ``feet_stagger_m``: mean fore-aft foot stagger (m) along heading once settled.
  """

  def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    self.foot_site_ids = _foot_site_ids(asset)
    self.foot_body_ids = _foot_body_ids(asset)
    self.waist_roll_id = _find_joint_idx(asset.joint_names, "waist_roll_joint")
    self.has_sensor = p.get("sensor_name", "feet_ground_contact") in env.scene.sensors
    n = env.num_envs
    self.hold_elapsed = torch.zeros(n, device=self.device)
    self.settled = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.settle_time = torch.zeros(n, device=self.device)
    self.min_pitch = torch.full((n,), float("inf"), device=self.device)
    self.max_roll = torch.zeros(n, device=self.device)
    self.max_waist_roll = torch.zeros(n, device=self.device)
    self.max_slip = torch.zeros(n, device=self.device)
    self.stagger_sum = torch.zeros(n, device=self.device)
    self.stagger_n = torch.zeros(n, device=self.device)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.hold_elapsed[ids] = 0.0
    self.settled[ids] = False
    self.settle_time[ids] = 0.0
    self.min_pitch[ids] = float("inf")
    self.max_roll[ids] = 0.0
    self.max_waist_roll[ids] = 0.0
    self.max_slip[ids] = 0.0
    self.stagger_sum[ids] = 0.0
    self.stagger_n[ids] = 0.0

  def _stop_times(self, env: ManagerBasedRlEnv, command_name: str, stop_at_s: float) -> torch.Tensor:
    if command_name in env.command_manager.active_terms:
      term = env.command_manager.get_term(command_name)
      stop_t = getattr(term, "stop_time_s", None)
      if stop_t is not None:
        return stop_t
    return torch.full((env.num_envs,), stop_at_s, device=self.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    stop_at_s: float = 3.0,
    vel_tol: float = 0.05,
    yaw_tol: float | None = None,
    hold_s: float = 0.2,
    brake_window_s: float = 1.5,
    stagger_after_s: float = 2.0,
    command_name: str = "twist",
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    nan = torch.full((env.num_envs,), float("nan"), device=self.device)
    asset: Entity = env.scene[asset_cfg.name]
    t = env.episode_length_buf.float() * env.step_dt
    stop_t = self._stop_times(env, command_name, stop_at_s)
    in_window = (t >= stop_t) & (t <= stop_t + brake_window_s)

    if kind == "settle_s":
      after_stop = t >= stop_t
      speed = asset.data.root_link_lin_vel_b[:, :2].norm(dim=-1)
      slow = after_stop & (speed < vel_tol)
      if yaw_tol is not None:
        slow = slow & (asset.data.root_link_ang_vel_b[:, 2].abs() < yaw_tol)
      self.hold_elapsed = torch.where(slow, self.hold_elapsed + env.step_dt, 0.0)
      newly_settled = ~self.settled & (self.hold_elapsed >= hold_s)
      self.settle_time = torch.where(
        newly_settled, (t - hold_s - stop_t).clamp(min=0.0), self.settle_time
      )
      self.settled |= newly_settled
      return torch.where(self.settled, self.settle_time, (t - stop_t).clamp(min=0.0))
    if kind == "min_pitch_deg":
      _, pitch = _quat_roll_pitch_deg(asset.data.root_link_quat_w)
      self.min_pitch = torch.where(
        in_window, torch.minimum(self.min_pitch, pitch), self.min_pitch
      )
      return torch.where(torch.isfinite(self.min_pitch), self.min_pitch, nan)
    if kind == "brake_roll_max_deg":
      roll, _ = _quat_roll_pitch_deg(asset.data.root_link_quat_w)
      self.max_roll = torch.where(
        in_window, torch.maximum(self.max_roll, roll.abs()), self.max_roll
      )
      return torch.where(t >= stop_t, self.max_roll, nan)
    if kind == "waist_roll_max_deg":
      if self.waist_roll_id is None:
        return nan
      wroll = torch.rad2deg(asset.data.joint_pos[:, self.waist_roll_id]).abs()
      self.max_waist_roll = torch.where(
        in_window, torch.maximum(self.max_waist_roll, wroll), self.max_waist_roll
      )
      return torch.where(t >= stop_t, self.max_waist_roll, nan)
    if kind == "foot_slip_max":
      if not self.has_sensor or self.foot_body_ids is None:
        return nan
      found = (env.scene[sensor_name].data.found[:, :2] > 0).float()
      fvel = asset.data.body_link_lin_vel_w[:, self.foot_body_ids, :2].norm(dim=-1)
      slip = (fvel * found).max(dim=-1).values
      self.max_slip = torch.where(
        in_window, torch.maximum(self.max_slip, slip), self.max_slip
      )
      return torch.where(t >= stop_t, self.max_slip, nan)
    if kind == "feet_stagger_m":
      if self.foot_site_ids is None:
        return nan
      feet = asset.data.site_pos_w[:, self.foot_site_ids, :2]
      h = torch.stack([asset.data.heading_w.cos(), asset.data.heading_w.sin()], dim=-1)
      cur = ((feet[:, 0] - feet[:, 1]) * h).sum(dim=-1).abs()
      settled_win = t >= stop_t + stagger_after_s
      self.stagger_sum += torch.where(settled_win, cur, 0.0)
      self.stagger_n += settled_win.float()
      return torch.where(self.stagger_n > 0, self.stagger_sum / self.stagger_n.clamp(min=1.0), cur)
    raise ValueError(f"Unknown stop_quality kind: {kind!r}")


class base_rp_rate_hf_rms(ManagerTermBase):
  """High-pass (>``cutoff_hz``) base roll/pitch angular-velocity RMS (rad/s).

  Captures closed-loop shaking/resonance (typically 4–10 Hz under hardware lag)
  separately from low-frequency 1–2 Hz walking sway.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    n, dev = env.num_envs, env.device
    cutoff_hz = float(cfg.params.get("cutoff_hz", 4.0))
    self._alpha = 1.0 / (1.0 + 2.0 * math.pi * cutoff_hz * float(env.step_dt))
    self._prev_x = torch.zeros(n, 2, device=dev)
    self._hp = torch.zeros(n, 2, device=dev)
    self._has_prev = torch.zeros(n, dtype=torch.bool, device=dev)
    self._sq_sum = torch.zeros(n, device=dev)
    self._n = torch.zeros(n, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._prev_x[ids] = 0.0
    self._hp[ids] = 0.0
    self._has_prev[ids] = False
    self._sq_sum[ids] = 0.0
    self._n[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    cutoff_hz: float = 4.0,
    settle_s: float = 1.0,
  ) -> torch.Tensor:
    del cutoff_hz
    asset: Entity = env.scene[asset_cfg.name]
    x = asset.data.root_link_ang_vel_b[:, :2]
    hp = self._alpha * (self._hp + x - self._prev_x)
    self._hp = torch.where(self._has_prev[:, None], hp, torch.zeros_like(hp))
    self._prev_x = x.clone()
    self._has_prev[:] = True
    t = env.episode_length_buf.float() * env.step_dt
    active = t >= settle_s
    # Mean across roll and pitch axes so scale matches per-axis >4 Hz gyro RMS.
    sq = 0.5 * (self._hp[:, 0].square() + self._hp[:, 1].square())
    self._sq_sum += torch.where(active, sq, 0.0)
    self._n += active.float()
    nan = torch.full((env.num_envs,), float("nan"), device=env.device)
    return torch.where(self._n > 0, (self._sq_sum / self._n.clamp(min=1.0)).sqrt(), nan)


class foot_impact_stats(ManagerTermBase):
  """Foot impact forces after ``settle_s``: mean touchdown force and peak stance force (N)."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    n, dev = env.num_envs, env.device
    self._td_sum = torch.zeros(n, device=dev)
    self._td_n = torch.zeros(n, device=dev)
    self._peak = torch.zeros(n, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._td_sum[ids] = 0.0
    self._td_n[ids] = 0.0
    self._peak[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    sensor_name: str = "feet_ground_contact",
    settle_s: float = 1.0,
  ) -> torch.Tensor:
    nan = torch.full((env.num_envs,), float("nan"), device=env.device)
    if sensor_name not in env.scene.sensors:
      return nan
    sensor = env.scene[sensor_name]
    if sensor.data.force is None:
      return nan
    active = (env.episode_length_buf.float() * env.step_dt) >= settle_s
    fmag = sensor.data.force[:, :2].norm(dim=-1)  # (N, 2)
    if kind == "touchdown_mean_n":
      fc = sensor.compute_first_contact(dt=env.step_dt)[:, :2].float()
      self._td_sum += torch.where(active, (fmag * fc).sum(dim=-1), 0.0)
      self._td_n += torch.where(active, fc.sum(dim=-1), 0.0)
      return torch.where(self._td_n > 0, self._td_sum / self._td_n.clamp(min=1.0), nan)
    if kind == "peak_force_n":
      step_peak = fmag.max(dim=-1).values
      self._peak = torch.where(active, torch.maximum(self._peak, step_peak), self._peak)
      return torch.where(self._peak > 0, self._peak, nan)
    raise ValueError(f"Unknown foot_impact_stats kind: {kind!r}")


class slow_push_quality(ManagerTermBase):
  """Response to a slow sustained pull/push while standing. Use reduce="last".

  ``kind``:
    - ``first_step_s``: time after ``start_s`` until either foot lifts off (NaN if never).
    - ``peak_pitch_deg``: peak |trunk pitch| (deg) during push + recovery.
    - ``min_pitch_deg``: minimum (most backward) trunk pitch (deg) during push + recovery.
    - ``com_max_cm``: peak |CoM - sole center| along x (cm) during push.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    p = cfg.params
    asset: Entity = env.scene[p.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
    self.foot_site_ids = _foot_site_ids(asset)
    n, dev = env.num_envs, env.device
    self.first_step = torch.full((n,), float("nan"), device=dev)
    self.peak_pitch = torch.zeros(n, device=dev)
    self.min_pitch = torch.full((n,), float("inf"), device=dev)
    self.com_max = torch.zeros(n, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.first_step[ids] = float("nan")
    self.peak_pitch[ids] = 0.0
    self.min_pitch[ids] = float("inf")
    self.com_max[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    kind: str,
    start_s: float = 2.0,
    end_s: float = 4.0,
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    nan = torch.full((env.num_envs,), float("nan"), device=self.device)
    asset: Entity = env.scene[asset_cfg.name]
    t = env.episode_length_buf.float() * env.step_dt
    in_push = (t >= start_s) & (t <= end_s)
    in_window = (t >= start_s) & (t <= end_s + 1.5)

    if kind == "first_step_s":
      if sensor_name not in env.scene.sensors:
        return nan
      found = env.scene[sensor_name].data.found[:, :2] > 0
      lifted = in_push & ~found.all(dim=-1) & torch.isnan(self.first_step)
      self.first_step = torch.where(lifted, t - start_s, self.first_step)
      return self.first_step
    if kind == "peak_pitch_deg":
      _, pitch = _quat_roll_pitch_deg(asset.data.root_link_quat_w)
      self.peak_pitch = torch.where(
        in_window, torch.maximum(self.peak_pitch, pitch.abs()), self.peak_pitch
      )
      return torch.where(t >= start_s, self.peak_pitch, nan)
    if kind == "min_pitch_deg":
      _, pitch = _quat_roll_pitch_deg(asset.data.root_link_quat_w)
      self.min_pitch = torch.where(
        in_window, torch.minimum(self.min_pitch, pitch), self.min_pitch
      )
      return torch.where(torch.isfinite(self.min_pitch), self.min_pitch, nan)
    if kind == "com_max_cm":
      if self.foot_site_ids is None:
        return nan
      mass = env.sim.model.body_mass[:, asset.indexing.body_ids]
      com = (mass.unsqueeze(-1) * asset.data.body_com_pos_w).sum(1) / mass.sum(1, keepdim=True)
      sole = asset.data.site_pos_w[:, self.foot_site_ids, :2].mean(dim=1)
      h = torch.stack([asset.data.heading_w.cos(), asset.data.heading_w.sin()], dim=-1)
      dx_cm = ((com[:, :2] - sole) * h).sum(dim=-1).abs() * 100.0
      self.com_max = torch.where(in_push, torch.maximum(self.com_max, dx_cm), self.com_max)
      return torch.where(t >= start_s, self.com_max, nan)
    raise ValueError(f"Unknown slow_push_quality kind: {kind!r}")
