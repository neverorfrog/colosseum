"""SOMA Retargeter worker for one native SOMA BVH, run in the ``soma`` pixi environment.

``--mode solve`` writes the robot CSV; ``--mode contacts`` writes the source's left/right
foot contact weights (for the T2 ground correction). Both use the same source placement:
MuJoCo axes, initial pelvis centred and facing +x.
"""
import argparse
from pathlib import Path

import numpy as np
import warp as wp

from soma_retargeter.io.bvh import load_bvh
from soma_retargeter.io.csv import save_csv
from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
from soma_retargeter.robotics.robot_registry import registry
from soma_retargeter.utils.newton_utils import get_filtered_joint_names
from soma_retargeter.utils.space_conversion_utils import FacingDirectionType, SpaceConverter
import newton


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=("contacts", "solve"), required=True)
  parser.add_argument("--source", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--target", required=True, help="SOMA robot target, e.g. booster_t2")
  parser.add_argument("--registration", type=Path, help="Extra robot registration folder")
  parser.add_argument("--device", default="cuda:0", help="Warp solve device; cpu works for small experiments")
  args = parser.parse_args()
  wp.set_device("cpu" if args.mode == "contacts" else args.device)
  skeleton, animation = load_bvh(str(args.source))
  converter = SpaceConverter(FacingDirectionType.MUJOCO)
  rotation = wp.mul(
    wp.transform(wp.vec3(0, 0, 0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), wp.radians(90.0))),
    converter.transform(wp.transform_identity()),
  )
  initial = np.asarray(animation.compute_global_transforms(0, rotation))
  hip = initial[skeleton.joint_index("Hips"), :3]
  left = initial[skeleton.joint_index("LeftLeg"), :2] - initial[skeleton.joint_index("RightLeg"), :2]
  forward = np.array([left[1], -left[0]]) / np.linalg.norm(left)
  shift = hip[:2] + forward
  transform = wp.mul(wp.transform(wp.vec3(-shift[0], -shift[1], 0), wp.quat_identity()), rotation)

  if args.mode == "contacts":
    from soma_retargeter.animation.contact_detection import BaselineAThresholds, detect_contacts_velocity_jerk
    thresholds = BaselineAThresholds(
      velocity_contact=0.1, jerk_contact=-0.05, velocity_uncontact=0.2,
      velocity_probably_lift_off=0.05, post_contact_jerk_window=5,
      transition_frames=4, edge_propagation_frames=8,
    )
    world = np.stack([np.asarray(animation.compute_global_transforms(f, transform)) for f in range(animation.num_frames)])
    contacts = np.asarray(detect_contacts_velocity_jerk(
      skeleton, animation, transform, ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"],
      thresholds, all_global_tx=world).contacts)
    np.savez(args.output, weights=np.stack([contacts[:, :2].max(1), contacts[:, 2:].max(1)], 1))
    return

  if args.registration is not None:
    registry.add_search_path(str(args.registration))
  pipeline = SomaRetargetingPipeline(skeleton, "soma", args.target)
  names = get_filtered_joint_names(pipeline.robot_builder, [newton.JointType.REVOLUTE])
  pipeline.add_input_motions([animation], [transform], True)
  buffers = pipeline.execute()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  save_csv(str(args.output), names, buffers[0])


if __name__ == "__main__":
  main()
