"""Retarget a folder of human clips onto the T2 with OmniRetarget, one process per clip.

Task types: ``robot_only`` (ground interaction), ``object_interaction`` (InterMimic box
carrying) and ``climbing`` (MOCAP climbing on static boxes). Each clip is saved as
``<save_dir>/<clip>_<augmentation>.npz`` with ``qpos`` (T, 38[+7]) at 30 fps.

Adapted from holosoma_retargeting's ``examples/robot_retarget.py`` and
``examples/parallel_robot_retarget.py`` (github.com/amazon-far/holosoma, Apache-2.0).

Usage:
    pixi run python -m colosseum.tools.retarget.omniretarget.pipeline \\
        --data-dir <clips> --save-dir <out> --task-type robot_only --data-format smplx
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tyro

from colosseum.tools.retarget.omniretarget import config as C
from colosseum.tools.retarget.omniretarget.mesh import (
  augment_object_poses,
  calculate_scale_factor,
  extract_foot_sticking_sequence_velocity,
  extract_object_first_moving_frame,
  load_intermimic_data,
  load_object_data,
  preprocess_motion_data,
  transform_from_human_to_world,
)
from colosseum.tools.retarget.omniretarget.retargeter import InteractionMeshRetargeter
from colosseum.tools.retarget.omniretarget.scene import ASSETS, build_model

_AUGMENTATION_TRANSLATION = np.array([0.2, 0.0, 0.0])
_DEFAULT_OBJECTS = {"robot_only": "ground", "object_interaction": "largebox", "climbing": "multi_boxes"}
_SUFFIX = {"smplx": ".npz", "smplh": ".pt"}


def task_constants(task_type: C.TaskType, data_format: str, task_config: C.TaskConfig) -> SimpleNamespace:
  """The robot, motion-format and object constants the retargeter reads."""
  fmt = C.FORMATS[data_format]
  return SimpleNamespace(
    ROBOT_DOF=C.ROBOT_DOF,
    ROBOT_HEIGHT=C.ROBOT_HEIGHT,
    FOOT_STICKING_LINKS=C.FOOT_STICKING_LINKS,
    MANUAL_LB=C.MANUAL_LB,
    MANUAL_UB=C.MANUAL_UB,
    MANUAL_COST=C.MANUAL_COST,
    NOMINAL_TRACKING_INDICES=C.NOMINAL_TRACKING_INDICES,
    DEMO_JOINTS=fmt.demo_joints,
    JOINTS_MAPPING=fmt.joints_mapping,
    TOE_NAMES=fmt.toe_names,
    DEFAULT_HUMAN_HEIGHT=fmt.default_human_height,
    OBJECT_NAME=task_config.object_name or _DEFAULT_OBJECTS[task_type],
  )


def find_clips(cfg: C.RetargetingConfig) -> list[Path]:
  """Clip sources: a file per clip, or a folder per sequence for climbing."""
  if cfg.task_type == "climbing":
    paths = sorted(p for p in cfg.data_dir.iterdir() if p.is_dir())
  else:
    suffix = _SUFFIX.get(cfg.data_format, ".npz")
    name = cfg.task_config.object_name if cfg.task_type == "object_interaction" else None
    paths = sorted(p for p in cfg.data_dir.glob(f"*{suffix}") if name is None or name in p.stem)
  if cfg.clips is not None:
    paths = [p for p in paths if p.stem in cfg.clips]
  return paths


def load_motion_data(task_type, data_format, path: Path, constants, task_config: C.TaskConfig):
  """(human_joints (T, J, 3), object_poses (T, 7) [qw, qx, qy, qz, x, y, z], smpl_scale)."""
  if task_type == "climbing":
    npy_files = sorted(path.glob("*.npy"))
    if not npy_files:
      raise FileNotFoundError(f"No .npy file found in {path}")
    human_joints = np.load(npy_files[0])[::4]  # MOCAP downsample
    object_poses = np.tile(np.array([[1, 0, 0, 0, 0, 0, 0]]), (human_joints.shape[0], 1))
    return human_joints, object_poses, constants.ROBOT_HEIGHT / (constants.DEFAULT_HUMAN_HEIGHT or 1.78)
  if data_format == "smplh":
    human_joints, object_poses = load_intermimic_data(str(path))
    heights = task_config.subject_heights or path.parent.parent / "height_dict.pkl"
    smpl_scale = calculate_scale_factor(path.stem, constants.ROBOT_HEIGHT, heights)
    if task_type == "object_interaction":
      return human_joints, object_poses, smpl_scale
  else:
    human_data = np.load(path)
    human_joints = human_data["global_joint_positions"]
    smpl_scale = constants.ROBOT_HEIGHT / human_data["height"]
  # Dummy object poses for robot_only
  object_poses = np.tile(np.array([[1, 0, 0, 0, 0, 0, 0]]), (human_joints.shape[0], 1))
  return human_joints, object_poses, smpl_scale


def setup_object_data(task_type, constants, object_dir, smpl_scale, task_config: C.TaskConfig, augmentation, scale_augmented):
  """(object points in the robot scene, object points of the demo, object mesh scale)."""
  if task_type == "robot_only":
    r = np.linspace(*task_config.ground_range, task_config.ground_size)
    X, Y = np.meshgrid(r, r)
    ground_pts = np.stack([X.flatten(), Y.flatten(), np.zeros(X.size)], axis=1)
    return ground_pts, ground_pts, None
  if task_type == "object_interaction":
    pts, pts_demo = load_object_data(ASSETS / f"{constants.OBJECT_NAME}.obj", smpl_scale=smpl_scale, sample_count=100)
    return pts, pts_demo, None
  # climbing
  np.random.seed(0)
  pts, pts_demo_original = load_object_data(
    object_dir / f"{constants.OBJECT_NAME}.obj",
    smpl_scale=smpl_scale,
    surface_weights=lambda p: (
      task_config.surface_weight_high if p[2] > task_config.surface_weight_threshold else task_config.surface_weight_low
    ),
    sample_count=100,
  )
  if augmentation:
    r = np.linspace(*task_config.climbing_ground_range, task_config.climbing_ground_size)
    X, Y = np.meshgrid(r, r)
    ground_pts = np.stack([X.flatten(), Y.flatten(), np.zeros(X.size)], axis=1)
    pts_demo = np.concatenate([pts_demo_original, ground_pts], axis=0)
    object_scale = scale_augmented
    pts = object_scale * pts_demo
  else:
    object_scale = np.array([1.0, 1.0, 1.0])
    pts_demo = pts_demo_original
    pts = pts_demo
  return pts, pts_demo, tuple(float(v) for v in object_scale * smpl_scale)


def _q_init_base(task_type, human_joints, object_poses, constants, retargeter) -> np.ndarray:
  """Initial qpos (pos, quat wxyz, zero joints) from the first human frame."""
  _, human_quat_init = transform_from_human_to_world(human_joints[0, 0, :], object_poses[0], np.zeros(3))
  if task_type == "climbing":
    root = human_joints[0, retargeter.demo_joints.index("Spine1")]
  else:
    root = human_joints[0, 0, :3]
  return np.concatenate([root, human_quat_init, np.zeros(constants.ROBOT_DOF)])


def _mujoco_order(object_poses: np.ndarray) -> np.ndarray:
  """[qw, qx, qy, qz, x, y, z] -> [x, y, z, qw, qx, qy, qz]."""
  return object_poses[:, [4, 5, 6, 0, 1, 2, 3]]


def initialize_robot_pose(
  task_type, human_joints, object_poses, constants, retargeter, augmentation, save_dir: Path, task_name,
  translation=None, rotation=0.0,
):
  """(q_init, q_nominal, object_poses_augmented, object_poses), poses in MuJoCo order.
  Augmentations start from (and track) the clip's original result."""
  if translation is None:
    translation = _AUGMENTATION_TRANSLATION
  if task_type == "object_interaction" and augmentation:
    moving = extract_object_first_moving_frame(object_poses)
    augmented = augment_object_poses(object_poses, moving, human_joints[0, 0, :], translation, rotation)
    q_nominal = _load_original(save_dir, task_name)
    return q_nominal[0], q_nominal, _mujoco_order(augmented), _mujoco_order(object_poses)
  if task_type == "climbing" and augmentation:
    q_nominal = _load_original(save_dir, task_name)
    poses = _mujoco_order(object_poses)
    return q_nominal[0], q_nominal, poses, poses
  q_init = _q_init_base(task_type, human_joints, object_poses, constants, retargeter)
  poses = _mujoco_order(object_poses)
  return q_init, None, poses, poses


def _load_original(save_dir: Path, task_name: str) -> np.ndarray:
  original_path = save_dir / f"{task_name}_original.npz"
  if not original_path.exists():
    raise FileNotFoundError(f"Original file not found: {original_path}. Run without --augmentation first.")
  return np.load(original_path)["qpos"]


def augmentations(task_type: C.TaskType, augmentation: bool) -> list[dict]:
  if task_type == "robot_only" or not augmentation:
    return [{"name": "original", "translation": np.zeros(3), "rotation": 0.0, "scale": np.ones(3)}]
  if task_type == "object_interaction":
    augs = [{"name": "original", "translation": np.zeros(3), "rotation": 0.0}]
    for i, t in enumerate([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, -0.2, 0.0]]):
      augs.append({"name": f"trans_{i}", "translation": np.array(t), "rotation": 0.0})
    for i, r in enumerate([np.pi / 4, -np.pi / 4]):
      augs.append({"name": f"rot_{i}", "translation": np.array([0.0, 0.2 * (-1) ** i, 0.0]), "rotation": r})
    return augs
  return [{"name": "original", "scale": np.ones(3)}] + [
    {"name": f"z_scale_{z}", "scale": np.array([1, 1, z])} for z in [0.8, 0.9, 1.1, 1.2]
  ]


def retarget_clip(path: Path, cfg: C.RetargetingConfig) -> None:
  """Retarget one clip (and its augmentations)."""
  task_type = cfg.task_type
  data_format = "mocap" if task_type == "climbing" else cfg.data_format
  task_name = path.stem if task_type != "climbing" else path.name
  object_dir = (cfg.task_config.object_dir or path) if task_type == "climbing" else None
  constants = task_constants(task_type, data_format, cfg.task_config)
  human_joints_original, object_poses_original, smpl_scale = load_motion_data(
    task_type, data_format, path, constants, cfg.task_config
  )
  toe_names = constants.TOE_NAMES
  rc = cfg.retargeter

  for k, aug in enumerate(augmentations(task_type, cfg.augmentation)):
    file_name = cfg.save_dir / f"{task_name}_{aug['name']}.npz"
    if file_name.exists():
      continue
    human_joints = human_joints_original.copy()
    object_poses = object_poses_original.copy()
    pts, pts_demo, mesh_scale = setup_object_data(
      task_type, constants, object_dir, smpl_scale, cfg.task_config, k > 0, aug.get("scale")
    )
    model = build_model(constants.OBJECT_NAME, object_dir, mesh_scale or (1.0, 1.0, 1.0))
    retargeter = InteractionMeshRetargeter(
      task_constants=constants,
      model=model,
      q_a_init_idx=rc.q_a_init_idx,
      activate_joint_limits=rc.activate_joint_limits,
      activate_obj_non_penetration=rc.activate_obj_non_penetration,
      activate_foot_sticking=rc.activate_foot_sticking,
      foot_lock=rc.foot_lock,
      penetration_tolerance=rc.penetration_tolerance,
      foot_sticking_tolerance=rc.foot_sticking_tolerance,
      self_collision=rc.self_collision,
      step_size=rc.step_size,
      visualize=rc.visualize,
      debug=rc.debug,
      w_nominal_tracking_init=rc.w_nominal_tracking_init,
      **({"nominal_tracking_tau": rc.nominal_tracking_tau} if task_type == "climbing" else {}),
    )
    if task_type == "robot_only":
      human_joints = preprocess_motion_data(human_joints, retargeter, toe_names, smpl_scale)
    else:
      human_joints, object_poses, _ = preprocess_motion_data(
        human_joints, retargeter, toe_names, scale=smpl_scale, object_poses=object_poses
      )
    foot_sticking = extract_foot_sticking_sequence_velocity(human_joints, retargeter.demo_joints, toe_names)
    if task_type == "object_interaction":
      # No sticking at the start
      foot_sticking[0]["L_Toe"] = False
      foot_sticking[0]["R_Toe"] = False
    q_init, q_nominal, poses_augmented, object_poses = initialize_robot_pose(
      task_type, human_joints, object_poses, constants, retargeter, k > 0, cfg.save_dir, task_name,
      aug.get("translation"), aug.get("rotation", 0.0),
    )
    retargeter.retarget_motion(
      human_joint_motions=human_joints,
      object_poses=object_poses,
      object_poses_augmented=poses_augmented,
      object_points_local_demo=pts_demo,
      object_points_local=pts,
      foot_sticking_sequences=foot_sticking,
      q_a_init=q_init,
      q_nominal_list=q_nominal,
      original=(k == 0),
      dest_res_path=str(file_name),
    )


def main(cfg: C.RetargetingConfig) -> None:
  os.makedirs(cfg.save_dir, exist_ok=True)
  clips = find_clips(cfg)
  print(f"Task type: {cfg.task_type}, format: {cfg.data_format}, {len(clips)} clips -> {cfg.save_dir}")
  start = time.time()
  failed = 0
  if cfg.retargeter.visualize or len(clips) == 1:
    for path in clips:
      retarget_clip(path, cfg)
    if cfg.retargeter.visualize:
      input("Press Enter to exit ...")
  else:
    with ProcessPoolExecutor(max_workers=cfg.max_workers or mp.cpu_count()) as executor:
      futures = {executor.submit(retarget_clip, path, cfg): path for path in clips}
      for future in as_completed(futures):
        try:
          future.result()
          print(f"Completed: {futures[future]}")
        except Exception:
          print(f"Failed {futures[future]}:")
          traceback.print_exc()
          failed += 1
  print(f"{len(clips) - failed}/{len(clips)} clips in {time.time() - start:.1f} s")


if __name__ == "__main__":
  main(tyro.cli(C.RetargetingConfig))
