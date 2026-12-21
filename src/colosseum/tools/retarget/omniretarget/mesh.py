"""Interaction mesh, Laplacian coordinates and source-data helpers of OmniRetarget.

Adapted from holosoma_retargeting's ``src/utils.py`` (github.com/amazon-far/holosoma,
Apache-2.0); the code is unchanged apart from formatting and the subject-heights path.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation as R  # noqa: N817


def load_intermimic_data(file_path):
  """InterMimic .pt -> (human_joints (T, 52, 3), object_poses (T, 7) [qw, qx, qy, qz, x, y, z])."""
  intermimic_data = torch.load(file_path, map_location="cpu").detach().numpy()
  human_joints = intermimic_data[:, 162 : 162 + 52 * 3].reshape(-1, 52, 3)
  # Reorder quaternion from [qx, qy, qz, qw] to [qw, qx, qy, qz]
  object_poses = intermimic_data[:, 318:325][:, [6, 3, 4, 5, 0, 1, 2]]
  return human_joints, object_poses


def calculate_scale_factor(task_name, robot_height, heights_file: Path):
  """Robot height over the OMOMO subject's height (subject = first token of the name)."""
  with open(heights_file, "rb") as f:
    height_dict = pickle.load(f)
  return robot_height / height_dict[task_name.split("_")[0]]


def load_object_data(object_file, smpl_scale=0.714, sample_count=50, seed=42, surface_weights=None):
  """Sample points on an object mesh: (points, points * smpl_scale)."""
  print("Loading and sampling object mesh...")
  obj_mesh = trimesh.load(object_file, force="mesh")
  if surface_weights is not None:
    points = weighted_surface_sampling(obj_mesh, sample_count, surface_weights, seed)
  else:
    points, _ = trimesh.sample.sample_surface_even(obj_mesh, sample_count, seed=seed)
  points = np.array(points)
  return points, points * smpl_scale


def weighted_surface_sampling(mesh, sample_count, weight_func, seed=42):
  """Sample mesh surface points, faces weighted by area times ``weight_func(face center)``."""
  np.random.seed(seed)
  faces = mesh.faces
  vertices = mesh.vertices
  face_areas = []
  face_centers = []
  for face in faces:
    v1, v2, v3 = vertices[face]
    face_areas.append(0.5 * np.linalg.norm(np.cross(v2 - v1, v3 - v1)))
    face_centers.append((v1 + v2 + v3) / 3.0)
  face_areas = np.array(face_areas)
  face_centers = np.array(face_centers)
  weights = np.array([weight_func(center) for center in face_centers])
  weighted_areas = face_areas * weights
  face_probs = weighted_areas / np.sum(weighted_areas)
  sampled_face_indices = np.random.choice(len(faces), size=sample_count, p=face_probs)
  sampled_points = []
  for face_idx in sampled_face_indices:
    v1, v2, v3 = vertices[faces[face_idx]]
    r1, r2 = np.random.random(2)
    if r1 + r2 > 1:
      r1, r2 = 1 - r1, 1 - r2
    sampled_points.append(v1 + r1 * (v2 - v1) + r2 * (v3 - v1))
  return np.array(sampled_points)


def preprocess_motion_data(human_joints, retargeter, foot_names, scale=0.714, mat_height=0.1, object_poses=None):
  """Put the lowest toe on the floor (or on a ``mat_height`` mat), then scale the joints
  (and the object's horizontal position and height change)."""
  toe_indices = [retargeter.demo_joints.index(foot_names[0]), retargeter.demo_joints.index(foot_names[1])]
  z_min = human_joints[:, toe_indices, 2].min()
  if z_min >= mat_height:
    # On a mat.
    z_min -= mat_height
  human_joints[:, :, 2] -= z_min
  human_joints = human_joints * scale
  if object_poses is not None:
    object_poses[:, -3:-1] = object_poses[:, -3:-1] * scale
    object_z0 = object_poses[0, -1]
    object_poses[:, -1] = object_z0 + (object_poses[:, -1] - object_z0) * scale
    return human_joints, object_poses, extract_object_first_moving_frame(object_poses)
  return human_joints


def extract_object_first_moving_frame(object_poses, vel_threshold=0.0025):
  """First frame where the object starts moving."""
  object_vel_norm = np.linalg.norm(np.diff(object_poses, axis=0), axis=1)
  return np.argmax(object_vel_norm > vel_threshold)


def augment_object_poses(
  object_poses, object_moving_frame_idx, human_initial_root, local_translation=None, rotation_initial=0,
  translation_tau=50, rotation_tau=25,
):
  """Shift/rotate the object in the human frame, decaying after it starts moving."""
  if local_translation is None:
    local_translation = np.array([0, 0, 0])
  N = len(object_poses)
  object_poses_augmented = object_poses.copy()
  if (local_translation != 0).any():
    world_translation, _ = transform_from_human_to_world(human_initial_root, object_poses[0], local_translation)
    object_poses_augmented[:object_moving_frame_idx, -3:] += world_translation
    object_poses_augmented[object_moving_frame_idx:, -3:] += (
      world_translation
      * np.exp((object_moving_frame_idx - np.arange(object_moving_frame_idx, len(object_poses))) / translation_tau)[
        :, None
      ]
    )
  if rotation_initial != 0:
    rotation_list = np.zeros(N)
    rotation_list[:] = rotation_initial
    rotation_list[object_moving_frame_idx:] = rotation_initial * np.exp(
      (object_moving_frame_idx - np.arange(object_moving_frame_idx, N)) / rotation_tau
    )
    rotation = R.from_euler("z", rotation_list)
    object_quat = R.from_quat(object_poses[:, :4], scalar_first=True)
    object_poses_augmented[:, :4] = (rotation * object_quat).as_quat(scalar_first=True)
  return object_poses_augmented


def transform_from_human_to_world(human_initial_root, object_initial_pose, local_translation):
  """Human frame: origin at the root, x toward the object (horizontal), z up.
  Returns (local_translation in world, frame quaternion wxyz)."""
  human_to_object_2d = object_initial_pose[-3:-1] - human_initial_root[:2]
  x_axis_2d = human_to_object_2d / np.linalg.norm(human_to_object_2d)
  x_axis = np.array([x_axis_2d[0], x_axis_2d[1], 0.0])
  z_axis = np.array([0.0, 0.0, 1.0])
  y_axis = np.cross(z_axis, x_axis)
  y_axis = y_axis / np.linalg.norm(y_axis)
  rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
  quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)
  return rotation_matrix @ local_translation, quat


def transform_points_world_to_local(quat, trans, points_world):
  """World points (N, 3) into the frame (quat wxyz, trans)."""
  transform_matrix = trimesh.transformations.quaternion_matrix(quat)
  transform_matrix[:3, 3] = trans
  hom_points = np.hstack([points_world, np.ones((points_world.shape[0], 1))])
  return (np.linalg.inv(transform_matrix) @ hom_points.T).T[:, :3]


def transform_points_local_to_world(quat, trans, points_local):
  """Frame points (N, 3) into the world."""
  transform_matrix = trimesh.transformations.quaternion_matrix(quat)
  transform_matrix[:3, 3] = trans
  hom_points = np.hstack([points_local, np.ones((points_local.shape[0], 1))])
  return (transform_matrix @ hom_points.T).T[:, :3]


def create_interaction_mesh(vertices: np.ndarray):
  """Delaunay tetrahedralization of the human and object points: (vertices, tetrahedra)."""
  return vertices, Delaunay(vertices).simplices


def get_adjacency_list(tetrahedra, num_vertices):
  adj = [set() for _ in range(num_vertices)]
  for tet in tetrahedra:
    for i in range(4):
      for j in range(i + 1, 4):
        u, v = tet[i], tet[j]
        adj[u].add(v)
        adj[v].add(u)
  return [list(s) for s in adj]


def calculate_laplacian_coordinates(vertices, adj_list, epsilon=1e-6, uniform_weight=True):
  """Each vertex minus the (weighted) mean of its neighbors, (N, 3)."""
  laplacian = np.zeros_like(vertices)
  for i in range(len(vertices)):
    neighbors_indices = adj_list[i]
    if len(neighbors_indices) > 0:
      vi = vertices[i]
      neighbor_positions = vertices[neighbors_indices]
      distances = np.linalg.norm(vi - neighbor_positions, axis=1)
      weights = np.ones_like(distances) if uniform_weight else 1.0 / (1.5 * distances + epsilon)
      center_of_neighbors = np.sum(weights[:, np.newaxis] * neighbor_positions, axis=0) / np.sum(weights)
      laplacian[i] = vi - center_of_neighbors
  return laplacian


def calculate_laplacian_matrix(vertices, adj_list, epsilon=1e-6, uniform_weight=True):
  """(N, N) Laplacian matrix of the mesh."""
  N = len(vertices)
  laplacian_matrix = np.zeros((N, N))
  for i in range(N):
    neighbors_indices = adj_list[i]
    if len(neighbors_indices) > 0:
      if uniform_weight:
        weights = np.ones(len(neighbors_indices)) / len(neighbors_indices)
      else:
        distances = np.linalg.norm(vertices[i] - vertices[neighbors_indices], axis=1)
        weights = 1.0 / (distances + epsilon)
        weights = weights / np.sum(weights)
      laplacian_matrix[i, i] = 1.0
      for j, neighbor_idx in enumerate(neighbors_indices):
        laplacian_matrix[i, neighbor_idx] = -weights[j]
  return laplacian_matrix


def extract_foot_sticking_sequence_velocity(smpl_joints, demo_joints, foot_names, velocity_threshold=0.01):
  """Per frame {"L_Toe", "R_Toe"}: the toe's xy step is at most ``velocity_threshold``."""
  left_toe_idx = demo_joints.index(foot_names[0])
  right_toe_idx = demo_joints.index(foot_names[1])
  left_toe_velocity = np.linalg.norm(np.diff(smpl_joints[:, left_toe_idx, :2], axis=0), axis=1)
  right_toe_velocity = np.linalg.norm(np.diff(smpl_joints[:, right_toe_idx, :2], axis=0), axis=1)
  left_toe_velocity = np.concatenate([[velocity_threshold + 1], left_toe_velocity])
  right_toe_velocity = np.concatenate([[velocity_threshold + 1], right_toe_velocity])
  return [
    {"L_Toe": left_toe_velocity[i] <= velocity_threshold, "R_Toe": right_toe_velocity[i] <= velocity_threshold}
    for i in range(len(smpl_joints))
  ]
