"""Bounded repair of isolated IK spikes (holosoma's ``spike_repair.py``).

Runs of frames over a kinematic gate (backward differences of qpos) are replaced by a quintic
bridge between the last good frame before and the first good one after. A bridge must satisfy
every limit; otherwise the run is widened up to a cap and finally left as it is and reported.
"""

from __future__ import annotations

import numpy as np

ROOT_POS = slice(0, 3)
ROOT_QUAT = slice(3, 7)
JOINTS = slice(7, None)


def backward_difference(values: np.ndarray, fps: float) -> np.ndarray:
  """``(v[t] - v[t-1]) * fps``; the first frame repeats the second."""
  result = np.zeros_like(values)
  if len(values) > 1:
    result[1:] = np.diff(values, axis=0) * fps
    result[0] = result[1]
  return result


def continuous_quaternions(quat_wxyz: np.ndarray) -> np.ndarray:
  """Each quaternion's sign chosen to stay in the hemisphere of the previous one."""
  result = np.asarray(quat_wxyz, dtype=np.float64).copy()
  for i in range(1, len(result)):
    if np.dot(result[i - 1], result[i]) < 0.0:
      result[i] *= -1.0
  return result


def _quat_normalize(q):
  return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _quat_conj(q):
  out = np.array(q, dtype=np.float64, copy=True)
  out[..., 1:] *= -1.0
  return out


def _quat_mul(a, b):
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack((
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ), axis=-1)


def _quat_to_rotvec(q):
  q = _quat_normalize(np.asarray(q, dtype=np.float64))
  q = np.where(q[..., :1] < 0.0, -q, q)
  vector_norm = np.linalg.norm(q[..., 1:], axis=-1)
  angle = 2.0 * np.arctan2(vector_norm, np.clip(q[..., 0], -1.0, 1.0))
  scale = np.where(vector_norm > 1.0e-12, angle / np.maximum(vector_norm, 1.0e-12), 2.0)
  return q[..., 1:] * scale[..., None]


def _rotvec_to_quat(r):
  angle = np.linalg.norm(r, axis=-1)
  scale = np.where(angle > 1.0e-12, np.sin(0.5 * angle) / np.maximum(angle, 1.0e-12), 0.5)
  return np.concatenate((np.cos(0.5 * angle)[..., None], r * scale[..., None]), axis=-1)


def _root_angular_velocity(quat_wxyz, fps):
  q = continuous_quaternions(quat_wxyz)
  result = np.zeros((len(q), 3))
  if len(q) > 1:
    result[1:] = _quat_to_rotvec(_quat_mul(q[1:], _quat_conj(q[:-1]))) * fps
    result[0] = result[1]
  return result


def kinematic_violations(qpos: np.ndarray, fps: float, limits: dict[str, float]) -> np.ndarray:
  """Per-frame mask of frames over any kinematic gate (velocity from t-1..t, acceleration from t-2..t)."""
  root_lin_vel = backward_difference(qpos[:, ROOT_POS], fps)
  root_ang_vel = _root_angular_velocity(qpos[:, ROOT_QUAT], fps)
  joint_vel = backward_difference(qpos[:, JOINTS], fps)
  bad = np.linalg.norm(root_lin_vel, axis=1) > limits["root_linear_speed_m_s"]
  bad |= np.linalg.norm(root_ang_vel, axis=1) > limits["root_angular_speed_rad_s"]
  bad |= np.max(np.abs(joint_vel), axis=1) > limits["actuated_joint_speed_rad_s"]
  bad |= np.linalg.norm(backward_difference(root_lin_vel, fps), axis=1) > limits["root_linear_acceleration_m_s2"]
  bad |= np.linalg.norm(backward_difference(root_ang_vel, fps), axis=1) > limits["root_angular_acceleration_rad_s2"]
  bad |= np.max(np.abs(backward_difference(joint_vel, fps)), axis=1) > limits["actuated_joint_acceleration_rad_s2"]
  return bad


def _violation_runs(bad, merge_gap):
  indices = np.flatnonzero(bad)
  if len(indices) == 0:
    return []
  runs = []
  start = previous = int(indices[0])
  for value in indices[1:]:
    if int(value) - previous > merge_gap:
      runs.append((start, previous))
      start = int(value)
    previous = int(value)
  runs.append((start, previous))
  return runs


def _quintic(p0, v0, p1, v1, count, duration):
  """Quintic Hermite bridge with zero end accelerations; interior points only."""
  tau = (np.arange(1, count + 1) / (count + 1))[:, None]
  t3, t4, t5 = tau**3, tau**4, tau**5
  h0 = 1.0 - 10.0 * t3 + 15.0 * t4 - 6.0 * t5
  h1 = tau - 6.0 * t3 + 8.0 * t4 - 3.0 * t5
  h2 = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
  h3 = -4.0 * t3 + 7.0 * t4 - 3.0 * t5
  return h0 * p0 + h1 * duration * v0 + h2 * p1 + h3 * duration * v1


def _bridge(qpos, a, b, fps, joint_lower, joint_upper):
  """``qpos`` with frames a+1..b-1 replaced by a bridge from frame a to frame b."""
  out = np.array(qpos, dtype=np.float64, copy=True)
  count = b - a - 1
  if count <= 0:
    return out
  duration = (b - a) / fps
  va = (out[a] - out[a - 1]) * fps if a >= 1 else np.zeros(out.shape[1])
  vb = (out[b + 1] - out[b]) * fps if b + 1 < len(out) else np.zeros(out.shape[1])
  for part in (ROOT_POS, JOINTS):
    out[a + 1 : b, part] = _quintic(out[a, part], va[part], out[b, part], vb[part], count, duration)
  out[a + 1 : b, JOINTS] = np.clip(out[a + 1 : b, JOINTS], joint_lower, joint_upper)
  quats = continuous_quaternions(out[:, ROOT_QUAT])
  qa = quats[a]
  rb = _quat_to_rotvec(_quat_mul(quats[b], _quat_conj(qa)))
  wa = _quat_to_rotvec(_quat_mul(quats[a], _quat_conj(quats[a - 1]))) * fps if a >= 1 else np.zeros(3)
  wb = _quat_to_rotvec(_quat_mul(quats[b + 1], _quat_conj(quats[b]))) * fps if b + 1 < len(out) else np.zeros(3)
  rotvecs = _quintic(np.zeros(3), wa, rb, wb, count, duration)
  out[a + 1 : b, ROOT_QUAT] = _quat_normalize(_quat_mul(_rotvec_to_quat(rotvecs), qa))
  return out


def repair_kinematic_spikes(qpos, *, fps, limits, joint_lower, joint_upper, max_extension_frames=12,
                            merge_gap_frames=2, max_passes=3):
  """Repair isolated kinematic spikes; frames outside bridged runs are returned bit-identical."""
  source = np.asarray(qpos, dtype=np.float64)
  frame_count = len(source)
  current = source.copy()
  before = kinematic_violations(current, fps, limits)
  segments = []
  unrepaired = 0
  for _ in range(max_passes):
    bad = kinematic_violations(current, fps, limits)
    runs = [
      run for run in _violation_runs(bad, merge_gap_frames)
      if not any(s["run_start"] <= run[0] and run[1] <= s["run_end"] and not s["repaired"] for s in segments)
    ]
    if not runs:
      break
    for run_start, run_end in runs:
      repaired = False
      attempt = current
      a_eff = b_eff = 0
      for extension in range(max_extension_frames + 1):
        # speed[t] spans t-1..t and accel[t] spans t-2..t: run_start-1 is the earliest frame carrying the jump.
        a = run_start - 2 - extension
        b = run_end + 1 + extension
        if a < 0 and b > frame_count - 1:
          break
        if a < 0:
          attempt = current.copy()
          attempt[:b] = attempt[b]
          a_eff, b_eff = 0, b
        elif b > frame_count - 1:
          attempt = current.copy()
          attempt[a + 1 :] = attempt[a]
          a_eff, b_eff = a, frame_count - 1
        else:
          attempt = _bridge(current, a, b, fps, joint_lower, joint_upper)
          a_eff, b_eff = a, b
        window = slice(max(a_eff - 2, 0), min(b_eff + 3, frame_count))
        check = kinematic_violations(attempt[window], fps, limits)
        # The first two frames of the window difference against frames outside it.
        if not (check[2:].any() if window.start > 0 else check.any()):
          repaired = True
          break
      segments.append({"run_start": int(run_start), "run_end": int(run_end), "repaired": repaired})
      if repaired:
        current = attempt
      else:
        unrepaired += 1
  changed = np.flatnonzero(np.any(current != source, axis=1))
  report = {
    "violation_frames_before": int(before.sum()),
    "violation_frames_after": int(kinematic_violations(current, fps, limits).sum()),
    "segment_count": len(segments),
    "unrepaired_segment_count": unrepaired,
    "repaired_frame_fraction": float(len(changed) / max(frame_count, 1)),
  }
  return current, report
