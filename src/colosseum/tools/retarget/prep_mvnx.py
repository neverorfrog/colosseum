"""Xsens MVNX recording -> holosoma's prepped SMPL-X input (used by ``retarget``).

holosoma's smplx input is only the 22 SMPL-X body joint positions (z-up, meters) and
the subject's height. MVNX already stores global segment positions, and each Xsens
segment's origin is a joint, so the joints are read off directly (no SMPL fit).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

# SMPL-X body joint (holosoma's SMPLX_DEMO_JOINTS order) -> Xsens segment whose origin it is.
SMPLX_FROM_XSENS = {
  "Pelvis": "Pelvis",
  "L_Hip": "LeftUpperLeg",
  "R_Hip": "RightUpperLeg",
  "Spine1": "L3",
  "L_Knee": "LeftLowerLeg",
  "R_Knee": "RightLowerLeg",
  "Spine2": "T12",
  "L_Ankle": "LeftFoot",
  "R_Ankle": "RightFoot",
  "Spine3": "T8",
  "L_Foot": "LeftToe",
  "R_Foot": "RightToe",
  "Neck": "Neck",
  "L_Collar": "LeftShoulder",
  "R_Collar": "RightShoulder",
  "Head": "Head",
  "L_Shoulder": "LeftUpperArm",
  "R_Shoulder": "RightUpperArm",
  "L_Elbow": "LeftForeArm",
  "R_Elbow": "RightForeArm",
  "L_Wrist": "LeftHand",
  "R_Wrist": "RightHand",
}


def convert(path: Path, fps: int) -> tuple[np.ndarray, float]:
  root = ET.parse(path).getroot()
  ns = {"m": root.tag.split("}")[0][1:]}
  subject = root.find("m:subject", ns)
  segments = subject.find("m:segments", ns)
  names = [s.get("label") for s in segments]
  points = {
    s.get("label"): {
      p.get("label"): np.fromstring(p.find("m:pos_b", ns).text, sep=" ")
      for p in s.find("m:points", ns)
    }
    for s in segments
  }

  pos, tpose = [], None
  for f in subject.find("m:frames", ns):
    p = np.fromstring(f.find("m:position", ns).text, sep=" ").reshape(-1, 3)
    if f.get("type") == "normal":
      pos.append(p)
    elif f.get("type") == "tpose":
      tpose = (
        p,
        np.fromstring(f.find("m:orientation", ns).text, sep=" ").reshape(-1, 4),
      )
  pos = np.stack(pos)

  # Height as holosoma measures SMPL-X (whole body extent): T-pose top of head to lowest foot point.
  def tpose_point(segment: str, point: str) -> np.ndarray:
    i = names.index(segment)
    return tpose[0][i] + R.from_quat(tpose[1][i], scalar_first=True).apply(
      points[segment][point]
    )

  feet = [
    ("LeftFoot", "pLeftHeelFoot"),
    ("RightFoot", "pRightHeelFoot"),
    ("LeftToe", "pLeftToe"),
    ("RightToe", "pRightToe"),
  ]
  height = tpose_point("Head", "pTopOfHead")[2] - min(
    tpose_point(s, p)[2] for s, p in feet
  )

  step = float(subject.get("frameRate")) / fps
  assert step.is_integer(), (
    f"{path.name}: {subject.get('frameRate')} Hz is not a multiple of {fps}"
  )
  joints = pos[:: int(step), [names.index(s) for s in SMPLX_FROM_XSENS.values()]]

  # Xsens starts the pelvis at the origin, but holosoma's initial heading points from the
  # pelvis to the origin (NaN at zero distance): put the origin 1 m ahead of the subject.
  left = joints[0, 1, :2] - joints[0, 2, :2]
  forward = np.array([left[1], -left[0]]) / np.linalg.norm(left)
  joints[..., :2] -= joints[0, 0, :2] + forward
  return joints.astype(np.float32), float(height)
