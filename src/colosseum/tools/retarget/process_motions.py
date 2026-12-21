"""Post-process OmniRetarget clips into training-ready references, for any colosseum robot.

Called by ``retarget`` per clip (SOMA output only goes through ``resample`` and
``save``). One pass per clip, all in ``qpos`` space; velocities and forward kinematics
are computed once at the end, on **colosseum's** robot model:

  1. load           -- OmniRetarget ``qpos (T, 7+nj)`` @ 30 fps is resampled to
                       ``output_fps`` and root + joints low-passed
  2. level_feet     -- re-solve ankle roll so the sole is flat          [optional]
  3. clear_arms     -- roll the arms out of the torso proxies            [optional]
  4. fix_spikes     -- interpolate single-frame root-velocity snaps,
                       drop the clip if that fails                       [optional]
  5. level_floor    -- snap the stance foot to z=0 via root height       [optional]
  6. save           -- ``retargeted/<set>/<clip>.npz``

Output format (what ``AmpMotionDataset`` / mjlab tracking read):
    fps, joint_pos (T,nj), joint_vel (T,nj),
    body_pos_w / body_quat_w / body_lin_vel_w / body_ang_vel_w (T,nb,.),
    joint_names, body_names

Why the steps exist:

  * load: OmniRetarget FKs on its own model (extra foot/hand anchor spheres, a
    root-inclusive ``joint_pos``), so its body arrays are not ours. The two
    models share kinematics, so ``qpos`` transfers; the joint order is asserted.
  * level_feet: retargeted T1 clips put ankle roll near its +-0.44 rad limit,
    tilting the sole ~15 deg inner-edge-down all gait long. Ankle roll is the
    last leg joint, so the roll that makes the foot's lateral axis horizontal is
    closed-form given the ankle-pitch body's orientation R:
    ``roll = atan2(-R[2,1], R[2,2])``. Pitch is left alone (heel strike/toe off).
  * clear_arms: the T1 torso is wide relative to its shoulders, so retargeted
    arms hang inside it (~65% of frames). Per frame, bisect the smallest outward
    shoulder-roll offset that keeps the arm proxies ``ARM_MARGIN`` clear of the
    torso proxies, then dilate + smooth that offset in time so it adds no jitter.
  * fix_spikes: a few clips carry 1-2 frame root-planar acceleration spikes of
    50-200+ m/s^2 (a retargeting snap, not motion); genuine fast segments ramp
    over many frames and stay under ``--spike-accel``. Flagged runs are lerped
    (slerp for the root quat); a run touching a clip end has no anchor, so the
    clip is dropped, as is one still over threshold afterwards.
  * level_floor: root height carries the IK's drift (~1-4 cm above/below the
    floor). Per frame, the stance foot's lowest sole point gives a z offset,
    gap-filled and lightly smoothed so stance switches add no discontinuity.
  Mirroring is not done here: it happens at the algorithm level (``amp_mirror=True``).

Two FK conventions, silent if wrong: body velocities use ``mj_objectVelocity``
with ``mjOBJ_XBODY`` (body frame origin == mjlab's ``body_link_*_vel_w``, which
the tracking rewards compare against); a free joint's ``qvel[3:6]`` is in the
*local* frame, so the root angular velocity is computed locally.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
from loguru import logger
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation, Slerp

from colosseum.tools.retarget import robot_xml


@dataclass(frozen=True)
class RobotMotionSpec:
  joint_names: list[str]
  xml: Path
  feet: dict[str, tuple[str, str, str]]
  """side -> (ankle-pitch body, foot body carrying ``<side>_foot[1-4]_collision``,
  ankle-roll joint)."""
  torso_geoms: tuple[str, ...] = ()
  arms: dict[str, tuple[str, float, tuple[str, ...]]] | None = None
  """side -> (shoulder-roll joint, sign of "outward", arm proxy geoms); None if
  clear_arms is not set up for this robot."""
  ground_boxes: dict[str, str] | None = None
  """side -> the foot box that is the ground contact in training; level_floor puts it on
  the floor. None: the sole capsules."""


ROBOTS: dict[str, RobotMotionSpec] = {
  "t1": RobotMotionSpec(
    joint_names=list(robot_xml.joint_names("t1")),
    xml=robot_xml.XML["t1"],
    feet={
      "left": ("Ankle_Cross_Left", "left_foot_link", "Left_Ankle_Roll"),
      "right": ("Ankle_Cross_Right", "right_foot_link", "Right_Ankle_Roll"),
    },
    torso_geoms=("torso_lower_collision", "torso_upper_collision"),
    arms={
      "left": ("Left_Shoulder_Roll", +1.0, ("left_upper_arm_collision", "left_elbow_collision", "left_lower_arm_collision")),
      "right": ("Right_Shoulder_Roll", -1.0, ("right_upper_arm_collision", "right_elbow_collision", "right_lower_arm_collision")),
    },
  ),
  # No torso proxy boxes on the T2 (one waist mesh), so clear_arms is not set up
  # until a retargeted T2 clip shows the arms actually need it.
  "t2": RobotMotionSpec(
    joint_names=list(robot_xml.joint_names("t2")),
    xml=robot_xml.XML["t2"],
    feet={
      "left": ("left_ankle_pitch_link", "left_ankle_roll_link", "left_ankle_roll_joint"),
      "right": ("right_ankle_pitch_link", "right_ankle_roll_link", "right_ankle_roll_joint"),
    },
    ground_boxes={"left": "left_ankle_collision", "right": "right_ankle_collision"},
  ),
}

ARM_MARGIN = 0.01  # required arm-torso clearance (m)
ARM_MAX_OFFSET = 0.8  # largest outward roll correction searched (rad)
ARM_HOLD_S = 0.3  # a correction is held this long around the frames needing it
ARM_SMOOTH_S = 0.06  # gaussian sigma of the correction
SPIKE_PAD = 1  # frames a flagged run is extended by on each side
STANCE_MARGIN = 0.02  # a sole within this of its per-clip minimum height is stance (m)
FLOOR_SMOOTH_S = 0.03  # gaussian sigma of the floor offset
LEVEL_FADE_M = 0.04  # level_swing_feet=False: leveling fades out over this height above stance
LEVEL_SPEED_MIN, LEVEL_SPEED_FADE = 0.2, 0.5  # ... and from this foot speed over this range (m/s)


@dataclass
class ProcessConfig:
  """Per-set overrides come from the set's ``process`` mapping in ``sets/<set>.yaml``."""

  output_fps: float = 50.0
  """Raw clips only: target rate. 50 Hz == the 0.02 s control step."""
  filter_cutoff_hz: float = 8.0
  """Raw clips only: zero-phase low-pass on root and joints before differentiating. 0 disables."""
  filter_kind: Literal["butterworth", "gaussian"] = "gaussian"
  """Gaussian uses positive weights, so it keeps the joints inside their limits (the
  Butterworth rings up to 4 deg past them); cutoff is its nominal -3 dB frequency."""
  level_feet: bool = True
  level_swing_feet: bool = True
  """With level_feet: also flatten swinging feet. False levels a foot only while it
  stands: near the floor (fading out over ``LEVEL_FADE_M``) and slow (fading out over
  ``LEVEL_SPEED_FADE``), so a kick keeps the striking foot's roll even at the ball."""
  clear_arms: bool = True
  fix_spikes: bool = True
  spike_accel: float = 30.0
  """Root-planar acceleration (m/s^2) flagging a frame. 30 is what built the current
  T1 set; fix_velocity_spikes.py later defaulted to 15, never re-applied (at 15,
  four more walking clips are dropped instead of fixed)."""
  level_floor: bool = True


##
# Load / save.
##


def load_raw(src, fallback_fps: float, nj: int) -> tuple[np.ndarray, float]:
  """``qpos (T, 7+nj)`` and its frame rate from a raw OmniRetarget npz."""
  qpos = np.asarray(src["qpos"], dtype=np.float64)
  assert qpos.ndim == 2 and qpos.shape[1] == 7 + nj, f"expected qpos (T, {7 + nj}), got {qpos.shape}"
  # OmniRetarget's published dataset stores [quat, pos, joints]; the retargeter
  # writes MuJoCo order [pos, quat, joints]. Only one slice can be unit-norm.
  if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-3):
    hint = " (looks like [quat, pos, joints])" if np.allclose(np.linalg.norm(qpos[:, 0:4], axis=1), 1.0, atol=1e-3) else ""
    raise ValueError(f"qpos[:, 3:7] is not a unit quaternion track{hint}")
  fps = float(np.asarray(src["fps"]).reshape(-1)[0]) if "fps" in src.files else fallback_fps
  return qpos, fps


def resample(qpos: np.ndarray, in_fps: float, out_fps: float) -> np.ndarray:
  """Lerp on position/joints, slerp on the root quaternion."""
  n_in = qpos.shape[0]
  t_in = np.arange(n_in) / in_fps
  t_out = np.arange(0.0, (n_in - 1) / in_fps, 1.0 / out_fps)
  out = np.empty((t_out.shape[0], qpos.shape[1]))
  for col in np.r_[0:3, 7 : qpos.shape[1]]:
    out[:, col] = np.interp(t_out, t_in, qpos[:, col])
  # scipy quaternions are xyzw, MuJoCo's wxyz.
  out[:, [4, 5, 6, 3]] = Slerp(t_in, Rotation.from_quat(qpos[:, [4, 5, 6, 3]]))(t_out).as_quat()
  return out


def lowpass(
  x: np.ndarray, fps: float, cutoff_hz: float,
  kind: Literal["butterworth", "gaussian"] = "butterworth",
) -> np.ndarray:
  """Explicit filter choice; Gaussian avoids ringing beyond scalar input bounds."""
  if kind == "gaussian":
    if not 0 < cutoff_hz < fps / 2:
      raise ValueError("Gaussian cutoff must be positive and below Nyquist")
    sigma = np.sqrt(np.log(2.0)) * fps / (2.0 * np.pi * cutoff_hz)
    return gaussian_filter1d(x, sigma=sigma, axis=0, mode="nearest")
  if kind != "butterworth":
    raise ValueError(f"Unknown low-pass filter: {kind}")
  b, a = butter(4, cutoff_hz / (0.5 * fps), btype="low")
  if x.shape[0] <= 3 * max(len(a), len(b)):
    logger.warning(f"clip too short to filter ({x.shape[0]} frames); skipping low-pass")
    return x
  return filtfilt(b, a, x, axis=0)


##
# Steps. Each takes and returns qpos (T, nq).
##


def sole_points(model: mujoco.MjModel, foot_body: str) -> tuple[np.ndarray, float]:
  """Capsule endpoints of the four sole geoms (foot frame) and their radius."""
  side = foot_body.split("_")[0]
  pts, radius = [], 0.0
  for g in range(model.ngeom):
    if not re.fullmatch(rf"{side}_foot[1-4]_collision", model.geom(g).name):
      continue
    axis = np.zeros(3)
    mujoco.mju_rotVecQuat(axis, np.array([0.0, 0.0, 1.0]), model.geom_quat[g])
    half = model.geom_size[g, 1]
    pts += [model.geom_pos[g] + half * axis, model.geom_pos[g] - half * axis]
    radius = float(model.geom_size[g, 0])
  assert len(pts) == 8, f"expected 4 sole capsules on {foot_body}, got {len(pts) // 2}"
  return np.array(pts), radius


def sole_heights(model: mujoco.MjModel, spec: RobotMotionSpec, qpos: np.ndarray) -> dict[str, np.ndarray]:
  """Per-frame lowest sole point of each foot (m)."""
  data = mujoco.MjData(model)
  sole = {k: sole_points(model, v[1]) for k, v in spec.feet.items()}
  z = {k: np.empty(len(qpos)) for k in spec.feet}
  for t in range(len(qpos)):
    data.qpos[:] = qpos[t]
    mujoco.mj_kinematics(model, data)
    for k, (_, foot, _) in spec.feet.items():
      b = model.body(foot).id
      pts, r = sole[k]
      z[k][t] = (data.xpos[b] + pts @ data.xmat[b].reshape(3, 3).T)[:, 2].min() - r
  return z


def level_feet(
  model: mujoco.MjModel, spec: RobotMotionSpec, qpos: np.ndarray, fps: float, swing: bool = True
) -> np.ndarray:
  data = mujoco.MjData(model)
  new = qpos.copy()
  if not swing:
    z = sole_heights(model, spec, qpos)
    foot = {k: np.empty((len(qpos), 3)) for k in spec.feet}
    for t in range(len(qpos)):
      data.qpos[:] = qpos[t]
      mujoco.mj_kinematics(model, data)
      for k, (_, body, _) in spec.feet.items():
        foot[k][t] = data.xpos[model.body(body).id]
    weight = {}
    for k, v in z.items():
      speed = np.linalg.norm(np.gradient(foot[k], 1.0 / fps, axis=0), axis=-1)
      low = np.clip(1.0 - (v - v.min() - STANCE_MARGIN) / LEVEL_FADE_M, 0.0, 1.0)
      slow = np.clip(1.0 - (speed - LEVEL_SPEED_MIN) / LEVEL_SPEED_FADE, 0.0, 1.0)
      weight[k] = low * slow
  for t in range(len(new)):
    data.qpos[:] = new[t]
    mujoco.mj_kinematics(model, data)
    for side, (pitch_body, _, roll_joint) in spec.feet.items():
      R = data.xmat[model.body(pitch_body).id].reshape(3, 3)
      j = model.joint(roll_joint).id
      lo, hi = model.jnt_range[j]
      adr = model.jnt_qposadr[j]
      roll = np.clip(np.arctan2(-R[2, 1], R[2, 2]), lo, hi)
      new[t, adr] = roll if swing else weight[side][t] * roll + (1.0 - weight[side][t]) * new[t, adr]
  return new


def clear_arms(model: mujoco.MjModel, spec: RobotMotionSpec, qpos: np.ndarray, fps: float) -> np.ndarray:
  data = mujoco.MjData(model)

  def clearance(q: np.ndarray, geoms: tuple[str, ...]) -> float:
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    return min(
      mujoco.mj_geomDistance(model, data, model.geom(a).id, model.geom(t).id, 0.5, None)
      for a in geoms
      for t in spec.torso_geoms
    )

  new = qpos.copy()
  for joint, out_sign, geoms in spec.arms.values():
    j = model.joint(joint).id
    adr = model.jnt_qposadr[j]
    lo, hi = model.jnt_range[j]
    need = np.zeros(len(qpos))
    for t in range(len(qpos)):
      if clearance(qpos[t], geoms) >= ARM_MARGIN:
        continue
      a, b = 0.0, ARM_MAX_OFFSET
      q = qpos[t].copy()
      for _ in range(14):
        mid = 0.5 * (a + b)
        q[adr] = np.clip(qpos[t, adr] + out_sign * mid, lo, hi)
        if clearance(q, geoms) >= ARM_MARGIN:
          b = mid
        else:
          a = mid
      need[t] = b
    hold = max(1, int(round(ARM_HOLD_S * fps)))
    offset = gaussian_filter1d(maximum_filter1d(need, size=hold), sigma=ARM_SMOOTH_S * fps)
    new[:, adr] = np.clip(qpos[:, adr] + out_sign * offset, lo, hi)
  return new


def planar_accel(qpos: np.ndarray, dt: float) -> np.ndarray:
  vel = np.gradient(qpos[:, 0:2], dt, axis=0)
  return np.linalg.norm(np.gradient(vel, dt, axis=0), axis=1)


def fix_spikes(qpos: np.ndarray, fps: float, threshold: float) -> tuple[np.ndarray | None, str]:
  """(fixed qpos, note), or (None, reason) when the clip has to be dropped."""
  accel = planar_accel(qpos, 1.0 / fps)
  flagged = np.nonzero(accel > threshold)[0]
  if len(flagged) == 0:
    return qpos, ""
  new = qpos.copy()
  # Contiguous flagged runs, padded, each replaced by interpolation between the
  # frames just outside it.
  for run in np.split(flagged, np.nonzero(np.diff(flagged) > 1)[0] + 1):
    a, b = max(0, run[0] - SPIKE_PAD), min(len(new) - 1, run[-1] + SPIKE_PAD)
    if a <= 0 or b >= len(new) - 1:
      return None, f"flagged run touches clip boundary, peak accel {accel.max():.0f} m/s^2"
    s = np.arange(1, b - a) / (b - a)
    for col in np.r_[0:3, 7 : new.shape[1]]:
      new[a + 1 : b, col] = new[a, col] + s * (new[b, col] - new[a, col])
    new[a + 1 : b, [4, 5, 6, 3]] = Slerp([0, 1], Rotation.from_quat(new[[a, b]][:, [4, 5, 6, 3]]))(s).as_quat()
  after = planar_accel(new, 1.0 / fps).max()
  if after > threshold:
    return None, f"still {after:.0f} m/s^2 after interpolation"
  return new, f"peak accel {accel.max():.0f} -> {after:.0f} m/s^2"


def box_heights(model: mujoco.MjModel, boxes: dict[str, str], qpos: np.ndarray) -> dict[str, np.ndarray]:
  """Per-frame lowest point of each box geom (m)."""
  data = mujoco.MjData(model)
  ids = {k: model.geom(name).id for k, name in boxes.items()}
  z = {k: np.empty(len(qpos)) for k in boxes}
  for t in range(len(qpos)):
    data.qpos[:] = qpos[t]
    mujoco.mj_kinematics(model, data)
    for k, g in ids.items():
      z[k][t] = data.geom_xpos[g, 2] - np.abs(data.geom_xmat[g].reshape(3, 3)[2]) @ model.geom_size[g]
  return z


def level_floor(model: mujoco.MjModel, spec: RobotMotionSpec, qpos: np.ndarray, fps: float) -> np.ndarray:
  z = box_heights(model, spec.ground_boxes, qpos) if spec.ground_boxes else sole_heights(model, spec, qpos)
  stance = {k: v < v.min() + STANCE_MARGIN for k, v in z.items()}
  contact_z = np.full(len(qpos), np.nan)
  both = stance["left"] & stance["right"]
  only_left = stance["left"] & ~stance["right"]
  only_right = stance["right"] & ~stance["left"]
  contact_z[both] = np.minimum(z["left"][both], z["right"][both])
  contact_z[only_left] = z["left"][only_left]
  contact_z[only_right] = z["right"][only_right]
  # Frames with no clear stance foot take the nearest ones' value.
  idx = np.arange(len(qpos))
  valid = ~np.isnan(contact_z)
  contact_z = np.interp(idx, idx[valid], contact_z[valid])
  new = qpos.copy()
  new[:, 2] -= gaussian_filter1d(contact_z, sigma=FLOOR_SMOOTH_S * fps)
  return new


##
# Main.
##


def process(model: mujoco.MjModel, spec: RobotMotionSpec, qpos: np.ndarray, fps: float,
            cfg: ProcessConfig) -> tuple[np.ndarray, str]:
  """Raw OmniRetarget ``qpos`` -> processed ``qpos`` at ``cfg.output_fps`` and a note
  of what was fixed. Raises if the clip has to be dropped."""
  if cfg.clear_arms and spec.arms is None:
    raise ValueError("clear_arms is not set up for this robot; set clear_arms: false")
  qpos = resample(qpos, fps, cfg.output_fps)
  fps = cfg.output_fps
  if cfg.filter_cutoff_hz > 0.0:
    # Root and joints together: filtering the joints under an unfiltered root
    # slides planted feet (39_39_*: stance slip 0.03 -> 0.14 m/s).
    quat = qpos[:, 3:7]  # wxyz, made sign-continuous before filtering
    quat[1:] *= np.where(np.cumsum(np.sum(quat[1:] * quat[:-1], axis=1) < 0) % 2, -1.0, 1.0)[:, None]
    qpos = lowpass(qpos, fps, cfg.filter_cutoff_hz, cfg.filter_kind)
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
  if cfg.level_feet:
    qpos = level_feet(model, spec, qpos, fps, cfg.level_swing_feet)
  if cfg.clear_arms:
    qpos = clear_arms(model, spec, qpos, fps)
  note = ""
  if cfg.fix_spikes:
    qpos, note = fix_spikes(qpos, fps, cfg.spike_accel)
    if qpos is None:
      raise ValueError(f"dropped by fix_spikes ({note})")
  if cfg.level_floor:
    qpos = level_floor(model, spec, qpos, fps)
  return qpos, note
