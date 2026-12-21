"""The retargeting scene: colosseum's T2 plus a floor, the foot points the solver pins and
the optional object, built in code from ``robots/t2`` (no scene XML)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from colosseum.tools.retarget import robot_xml

ASSETS = Path(__file__).parent / "assets"

# Sole points of each ankle-roll link: heel (1, 2), ball (3, 4), toe tip (5), on the sole
# of the foot collision box (z -0.0325 with the 5 mm radius).
_FOOT_POINTS = {
  "left": ((-0.065, 0.01), (-0.065, -0.01), (0.107, 0.024), (0.107, -0.024), (0.15, 0.0)),
  "right": ((-0.065, -0.01), (-0.065, 0.01), (0.107, -0.024), (0.107, 0.024), (0.15, 0.0)),
}


def build_model(object_name: str = "ground", object_dir: Path | None = None, scale=(1.0, 1.0, 1.0)) -> mujoco.MjModel:
  """T2 + "ground" plane + foot spheres; ``largebox``: a free box after the robot (its pose
  ends qpos); ``multi_boxes``: the climbing boxes of ``object_dir``, meshes at ``scale``."""
  spec = robot_xml.spec("t2")
  spec.worldbody.add_geom(
    name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1], condim=1, contype=1, conaffinity=1
  )
  for side, points in _FOOT_POINTS.items():
    ankle = spec.body(f"{side}_ankle_roll_link")
    for i, (x, y) in enumerate(points, start=1):
      body = ankle.add_body(name=f"{side}_foot_sphere_{i}_link", pos=[x, y, -0.0275])
      body.add_geom(
        name=f"{side}_foot_sphere_{i}_link", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
        contype=1, conaffinity=1, group=3, density=1000,
      )
  if object_name == "largebox":
    spec.add_mesh(name="largebox_mesh", file=str(ASSETS / "largebox.obj"))
    body = spec.worldbody.add_body(name="largebox_link")
    body.add_freejoint()
    body.add_geom(
      name="largebox", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="largebox_mesh", rgba=[0.7, 0.8, 0.9, 0.7],
      friction=[0.9, 0.5, 0.5],
    )
  elif object_name == "multi_boxes":
    _add_boxes(spec, Path(object_dir).resolve(), scale)
  elif object_name != "ground":
    raise ValueError(f"Unknown object: {object_name}")
  return spec.compile()


def _add_boxes(spec: mujoco.MjSpec, object_dir: Path, scale) -> None:
  """The static boxes of a climbing folder (``box_assets.xml``, ``box_body.xml``), meshes
  from its ``box_models`` at ``scale`` (holosoma rewrites the assets' scale the same way)."""
  for mesh in ET.parse(object_dir / "box_assets.xml").getroot().iter("mesh"):
    spec.add_mesh(
      name=mesh.get("name"), file=str(object_dir / "box_models" / Path(mesh.get("file")).name), scale=list(scale)
    )
  for body in ET.parse(object_dir / "box_body.xml").getroot().iter("body"):
    b = spec.worldbody.add_body(name=body.get("name"), pos=_floats(body.get("pos", "0 0 0")), quat=_floats(body.get("quat", "1 0 0 0")))
    for geom in body.iter("geom"):
      b.add_geom(
        name=geom.get("name"), type=mujoco.mjtGeom.mjGEOM_MESH, meshname=geom.get("mesh"),
        pos=_floats(geom.get("pos", "0 0 0")), quat=_floats(geom.get("quat", "1 0 0 0")), contype=1, conaffinity=1,
        rgba=[0.3, 0.7, 0.9, 0.5],
      )


def _floats(text: str) -> list[float]:
  return [float(v) for v in text.split()]
