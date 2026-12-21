"""Robot facts the motion tools read straight from the MJCF in ``robots/<robot>/xmls``, so
they run in the ``retarget`` environment, which has no mjlab (``robots/<robot>/constants``
imports it)."""

from __future__ import annotations

import functools
import xml.etree.ElementTree as ET

import mujoco

from colosseum.utils import src_dir

XML = {robot: src_dir() / "robots" / robot / "xmls" / f"{robot}.xml" for robot in ("t1", "t2")}


@functools.cache
def joint_names(robot: str) -> tuple[str, ...]:
  """Hinge joints in XML depth-first order: MuJoCo's qpos order (``constants.JOINT_NAMES``)."""
  worldbody = ET.parse(XML[robot]).getroot().find("worldbody")
  return tuple(j.get("name") for j in worldbody.iter("joint") if j.get("type", "hinge") != "free")


def spec(robot: str) -> mujoco.MjSpec:
  """The MJCF without actuators and joint torque clamps, as ``constants.get_spec()``."""
  s = mujoco.MjSpec.from_file(str(XML[robot]))
  s.actuators.clear()
  for joint in s.joints:
    joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
  return s
