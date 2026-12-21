"""Source contacts and the contact-aware root lift (holosoma's ``support.py``, T2 bodies).

The source decides which bodies are on the ground (height above the clip's ground and speed);
every such body that is near the ground caps how far the root may be lifted, so the lift that
clears the ground never makes a supporting body float.
"""

from __future__ import annotations

import numpy as np

# Source joint -> T2 body whose collision geometry touches the ground.
CONTACT_BODIES = {
  "LeftFoot": "left_ankle_roll_link",
  "RightFoot": "right_ankle_roll_link",
  "LeftShin": "left_knee_pitch_link",
  "RightShin": "right_knee_pitch_link",
  "LeftHand": "left_wrist_roll_link",
  "RightHand": "right_wrist_roll_link",
  "Hips": "waist_yaw_link",
  "Chest": "trunk",
}
# Source joint-centre height above the ground below which the body counts as in contact.
SOURCE_CONTACT_HEIGHT_M = {
  "LeftFoot": 0.035, "RightFoot": 0.035, "LeftShin": 0.10, "RightShin": 0.10,
  "LeftHand": 0.06, "RightHand": 0.06, "Hips": 0.15, "Chest": 0.20,
}
SOURCE_CONTACT_SPEED_M_S = 0.25
# Robot geometry height under which a source-contact body is supporting.
SUPPORT_MAX_HEIGHT_M = {
  "LeftFoot": 0.02, "RightFoot": 0.02, "LeftShin": 0.05, "RightShin": 0.05,
  "LeftHand": 0.05, "RightHand": 0.05, "Hips": 0.05, "Chest": 0.05,
}
# A source-contact body whose robot geometry is higher than this floats.
FLOATING_HEIGHT_M = {
  "LeftFoot": 0.05, "RightFoot": 0.05, "LeftShin": 0.05, "RightShin": 0.05,
  "LeftHand": 0.08, "RightHand": 0.08, "Hips": 0.10, "Chest": 0.10,
}


def source_contacts(positions_by_name: dict[str, np.ndarray], fps: int) -> dict[str, np.ndarray]:
  """Per-body contact traces; the ground is the 1st percentile of the lowest contact joint."""
  names = [name for name in CONTACT_BODIES if name in positions_by_name]
  stack = np.stack([positions_by_name[name] for name in names])
  ground_z = float(np.quantile(np.min(stack[:, :, 2], axis=0), 0.01))
  contacts = {}
  for i, name in enumerate(names):
    positions = stack[i]
    speed = np.zeros(len(positions))
    if len(positions) > 1:
      speed[1:] = np.linalg.norm(np.diff(positions, axis=0), axis=1) * fps
      speed[0] = speed[1]
    contacts[name] = (positions[:, 2] <= ground_z + SOURCE_CONTACT_HEIGHT_M[name]) & (speed <= SOURCE_CONTACT_SPEED_M_S)
  return contacts


def contact_aware_root_z_correction(
  all_min_z: np.ndarray,
  body_min_z: dict[str, np.ndarray],
  source_contact: dict[str, np.ndarray],
  *,
  target_clearance_m: float,
  airborne_clearance_m: float,
  fps: int,
  max_correction_m: float,
  max_velocity_m_s: float,
  max_acceleration_m_s2: float,
  penetration_tolerance_m: float = 0.0,
) -> tuple[np.ndarray, dict]:
  """Root-z lift clearing the ground, capped by every supporting source-contact body, then
  smoothed to the velocity and acceleration bounds. A shortfall beyond the tolerance raises."""
  frame_count = len(all_min_z)
  required = np.maximum(0.0, target_clearance_m - all_min_z)
  cap = np.full(frame_count, max_correction_m)
  capping_body = np.full(frame_count, "", dtype=object)
  for name, z in body_min_z.items():
    contact = np.asarray(source_contact.get(name, np.zeros(frame_count, dtype=bool)), dtype=bool)
    supporting = contact & (z <= SUPPORT_MAX_HEIGHT_M[name])
    ceiling = max(float(airborne_clearance_m), FLOATING_HEIGHT_M[name])
    body_cap = np.where(supporting, np.maximum(0.0, ceiling - z), max_correction_m)
    capping_body[body_cap < cap] = name
    cap = np.minimum(cap, body_cap)
  shortfall = required - cap
  hard = shortfall > penetration_tolerance_m + 1.0e-9
  if np.any(hard):
    first = int(np.flatnonzero(hard)[0])
    raise ValueError(
      f"root lift exceeds the contact-aware cap: frame {first} required {required[first]:.4f} m, "
      f"cap {cap[first]:.4f} m ({capping_body[first]}), {int(hard.sum())} frames"
    )
  step = min(max_velocity_m_s / fps, max_acceleration_m_s2 / (2.0 * fps * fps))
  correction = np.minimum(required, cap)
  for i in range(1, frame_count):
    correction[i] = max(correction[i], correction[i - 1] - step)
  for i in range(frame_count - 2, -1, -1):
    correction[i] = max(correction[i], correction[i + 1] - step)
  correction = np.minimum(correction, cap + penetration_tolerance_m)
  over = shortfall > 1.0e-9
  report = {
    "max_correction_m": float(np.max(correction)),
    "corrected_frame_count": int(np.count_nonzero(correction > 1.0e-12)),
    "clipped_frame_count": int(np.count_nonzero(over)),
    "max_residual_penetration_m": float(np.max(shortfall[over])) if over.any() else 0.0,
  }
  return correction, report
