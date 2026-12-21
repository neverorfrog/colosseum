"""OmniRetarget's interaction-mesh retargeter (SQP over linearized constraints).

Adapted from holosoma_retargeting's ``src/interaction_mesh_retargeter.py``
(github.com/amazon-far/holosoma, Apache-2.0). Changes: the MuJoCo model is passed in
(``scene.build_model``), joint limits come from the hinge joints (our free joint is named),
and the viewer draws that model instead of a URDF.
"""

from __future__ import annotations

import dataclasses
import time
from types import SimpleNamespace

import cvxpy as cp
import mujoco
import numpy as np
import trimesh
import viser
from scipy import sparse as sp
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from colosseum.tools.retarget.omniretarget.config import FootLockConfig, SelfCollisionConfig
from colosseum.tools.retarget.omniretarget.mesh import (
  calculate_laplacian_coordinates,
  calculate_laplacian_matrix,
  create_interaction_mesh,
  get_adjacency_list,
  transform_points_local_to_world,
  transform_points_world_to_local,
)
from colosseum.tools.retarget.omniretarget.viewer import SceneView, create_motion_control_sliders


class InteractionMeshRetargeter:
  """Kinematic retargeting from human motion to the robot that preserves the spatial
  relations of an interaction mesh over the human joints and the object (or ground) points.

  Each SQP iteration solves, with linearized constraints and a trust region:
    1. [Cost] the Laplacian deformation in the object frame;
    2. [Constraint] non-penetration with the ground and (if activated) the object;
    3. [Constraint] foot sticking, if activated;
    4. [Constraint] joint limits, if activated;
    5. [Constraint] the trust region of dq.
  """

  def __init__(
    self,
    task_constants: SimpleNamespace,
    model: mujoco.MjModel,
    q_a_init_idx: int = -7,
    activate_foot_sticking: bool = True,
    activate_obj_non_penetration: bool = True,
    activate_joint_limits: bool = True,
    step_size: float = 0.2,
    collision_detection_threshold: float = 0.1,
    penetration_tolerance: float = 1e-3,
    foot_sticking_tolerance: float = 1e-3,
    foot_lock: FootLockConfig | None = None,
    self_collision: SelfCollisionConfig | None = None,
    visualize: bool = False,
    debug: bool = False,
    w_nominal_tracking_init: float = 5.0,
    nominal_tracking_tau: float = 10.0,
  ):
    """
    Args:
      q_a_init_idx: where the optimized variables start in the configuration: -7 the
        floating base, -3 its translation, 0 the actuated joints.
      step_size: trust region of each SQP iteration.
      collision_detection_threshold: distance below which collisions are detected.
      penetration_tolerance: tolerance of the non-penetration constraints.
      foot_sticking_tolerance: tolerance of the foot sticking constraints in x, y.
      foot_lock: explicit frame-range foot locking.
      nominal_tracking_tau: time constant of the nominal tracking cost.
    """
    self.object_name = task_constants.OBJECT_NAME
    self.collision_detection_threshold = collision_detection_threshold
    self.activate_foot_sticking = activate_foot_sticking
    self.activate_obj_non_penetration = activate_obj_non_penetration
    self.activate_joint_limits = activate_joint_limits
    self.foot_links = dict(zip(task_constants.FOOT_STICKING_LINKS, task_constants.FOOT_STICKING_LINKS, strict=False))
    self.penetration_tolerance = penetration_tolerance
    self.step_size = step_size
    self.visualize = visualize
    self.debug = debug
    self.demo_joints = task_constants.DEMO_JOINTS
    self.laplacian_match_links = task_constants.JOINTS_MAPPING
    self.task_constants = task_constants

    self.smplh_mapped_joint_indices = [self.demo_joints.index(name) for name in self.laplacian_match_links]

    self.laplacian_weights = 10
    self.smooth_weight = 0.2
    self.foot_sticking_tolerance = foot_sticking_tolerance
    self._init_foot_lock(foot_lock)

    self.robot_model = model
    self.robot_data = mujoco.MjData(self.robot_model)
    self._init_self_collision(self_collision)
    if self.visualize:
      self._setup_visualization()

    self.has_dynamic_object = self.robot_data.qpos.shape[0] > 7 + self.task_constants.ROBOT_DOF
    self.nq = self.robot_model.nq

    self.q_a_init_idx = q_a_init_idx
    self.q_a_indices = np.arange(7 + self.q_a_init_idx, 7 + self.task_constants.ROBOT_DOF)
    self.nq_a = len(self.q_a_indices)

    # Floating base (-inf, inf), then the robot's hinge joints (the object's free joint ends qpos).
    hinges = [j for j in range(self.robot_model.njnt) if self.robot_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    large_number = 1e6
    complete_lower_limits = np.concatenate([-large_number * np.ones(7), self.robot_model.jnt_range[hinges, 0]])
    complete_upper_limits = np.concatenate([large_number * np.ones(7), self.robot_model.jnt_range[hinges, 1]])
    self.q_a_lb = complete_lower_limits[self.q_a_indices]
    self.q_a_ub = complete_upper_limits[self.q_a_indices]
    self.q_a_lb[list(self.task_constants.MANUAL_LB)] = list(self.task_constants.MANUAL_LB.values())
    self.q_a_ub[list(self.task_constants.MANUAL_UB)] = list(self.task_constants.MANUAL_UB.values())

    # Prevent too much waist twist
    self.Q_diag = np.zeros(self.nq_a)
    self.Q_diag[list(self.task_constants.MANUAL_COST)] = list(self.task_constants.MANUAL_COST.values())

    self.w_nominal_tracking_init = w_nominal_tracking_init
    self.nominal_tracking_tau = nominal_tracking_tau
    self.track_nominal_indices = task_constants.NOMINAL_TRACKING_INDICES

  def _init_foot_lock(self, foot_lock: FootLockConfig | None) -> None:
    """Normalize the foot lock windows per side."""
    self.foot_lock = foot_lock or FootLockConfig()
    self._foot_lock_windows: dict[str, tuple[tuple[int, int], ...]] = {"left": (), "right": ()}
    self._foot_lock_z_floors: dict[str, tuple[float, ...]] = {"left": (), "right": ()}
    if self.foot_lock.windows is None:
      return
    for key, windows in self.foot_lock.windows.items():
      key_lower = key.lower()
      side = None
      if key_lower.startswith("l") or ("left" in key_lower):
        side = "left"
      elif key_lower.startswith("r") or ("right" in key_lower):
        side = "right"
      if side is None:
        continue
      normalized_windows: list[tuple[int, int]] = []
      z_floors: list[float] = []
      for window in windows:
        if len(window) == 3:
          start, end, z = int(window[0]), int(window[1]), float(window[2])
        elif len(window) == 2:
          start, end = int(window[0]), int(window[1])
          z = self.foot_lock.z_floor
        else:
          raise ValueError(f"Invalid foot lock window for {key}: {window}")
        if end < start:
          raise ValueError(f"Invalid foot lock window with end < start for {key}: {window}")
        normalized_windows.append((start, end))
        z_floors.append(z)
      self._foot_lock_windows[side] = tuple(normalized_windows)
      self._foot_lock_z_floors[side] = tuple(z_floors)

  def _init_self_collision(self, self_collision: SelfCollisionConfig | None) -> None:
    """Geom pairs of the configured self-collision body pairs."""
    sc = self_collision or SelfCollisionConfig()
    if sc.enable and not sc.pairs:
      from colosseum.tools.retarget.qc import training_body_pairs

      sc = dataclasses.replace(sc, pairs=training_body_pairs())
    self._self_collision_enabled = sc.enable and len(sc.pairs) > 0
    self._self_collision_tolerance = sc.tolerance
    self._self_collision_windows: list[tuple[int, int]] | None = sc.windows
    self._self_collision_geom_pairs: list[tuple[int, int]] = []
    self._sc_last_vis_frame = -1
    if not self._self_collision_enabled:
      return
    m = self.robot_model
    # body name -> geoms with collision enabled
    body_to_geoms: dict[str, list[int]] = {}
    for g in range(m.ngeom):
      if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
        continue
      body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
      body_to_geoms.setdefault(body_name, []).append(g)
    for body_a, body_b in sc.pairs:
      geoms_a = body_to_geoms.get(body_a, [])
      geoms_b = body_to_geoms.get(body_b, [])
      if not geoms_a:
        print(f"[SelfCollision] Warning: no collision geoms found for body '{body_a}'")
      if not geoms_b:
        print(f"[SelfCollision] Warning: no collision geoms found for body '{body_b}'")
      for ga in geoms_a:
        for gb in geoms_b:
          self._self_collision_geom_pairs.append((ga, gb))
    print(
      f"[SelfCollision] Initialized with {len(self._self_collision_geom_pairs)} geom pairs "
      f"from {len(sc.pairs)} body pairs, tolerance={sc.tolerance}m"
    )

  def _setup_visualization(self):
    self.server = viser.ViserServer()
    self.scene_view = SceneView(self.server, self.robot_model)

  def retarget_motion(
    self,
    human_joint_motions,
    object_poses,
    object_poses_augmented,
    object_points_local_demo,
    object_points_local,
    foot_sticking_sequences,
    q_a_init=None,
    q_nominal_list=None,
    original=True,
    dest_res_path=None,
  ):
    """Retarget a whole sequence frame by frame and save it to ``dest_res_path``.

    Args:
      human_joint_motions: (T, J, 3) joint positions.
      object_poses: (T, 7) demo object poses (pos, quat wxyz).
      object_poses_augmented: (T, 7) object poses of the robot scene.
      object_points_local_demo: demo object points in the object frame (array, or one per frame).
      object_points_local: robot-scene object points in the object frame (array, or one per frame).
      foot_sticking_sequences: per frame {"L_Toe": bool, "R_Toe": bool}.
      q_a_init: initial robot configuration.
      q_nominal_list: nominal configuration per frame (augmentations).

    Returns:
      (retargeted_motions, obj_pts_demo_list, obj_pts_list, tetrahedra)
    """
    num_frames = human_joint_motions.shape[0]
    if isinstance(object_points_local_demo, list):
      assert len(object_points_local_demo) == num_frames
    if isinstance(object_points_local, list):
      assert len(object_points_local) == num_frames
    if q_nominal_list is not None:
      q_locked_list = q_nominal_list
    else:
      q_locked_list = np.zeros((num_frames, self.nq))
      q_locked_list[0, self.q_a_indices] = q_a_init

    q_locked_list[:, -7:] = object_poses_augmented
    q = np.copy(q_locked_list[0])
    retargeted_motions = [q]

    tetrahedra = []
    obj_pts_demo_list = []  # scaled object pts
    obj_pts_list = []  # original size object pts

    print(f"\nStarting motion retargeting for {num_frames} frames...")

    with tqdm(range(num_frames)) as pbar:
      for i in pbar:
        object_quat_demo = object_poses[i, 3:]
        object_trans_demo = object_poses[i, :3]

        # Human joints, in the object frame
        human_mapped_joints = human_joint_motions[i, self.smplh_mapped_joint_indices]
        if self.object_name == "ground":
          human_mapped_joints_in_object = human_mapped_joints
        else:
          human_mapped_joints_in_object = transform_points_world_to_local(
            object_quat_demo, object_trans_demo, human_mapped_joints
          )

        obj_pts_demo_i = (
          object_points_local_demo[i] if isinstance(object_points_local_demo, list) else object_points_local_demo
        )
        obj_pts_i = object_points_local[i] if isinstance(object_points_local, list) else object_points_local

        source_vertices, source_tetrahedra = create_interaction_mesh(
          np.vstack([human_mapped_joints_in_object, obj_pts_demo_i])
        )
        tetrahedra.append(source_tetrahedra)

        if self.debug:
          object_quat = object_poses_augmented[i, 3:]
          object_trans = object_poses_augmented[i, :3]
          obj_pts_demo = transform_points_local_to_world(object_quat_demo, object_trans_demo, obj_pts_demo_i)
          obj_pts = transform_points_local_to_world(object_quat, object_trans, obj_pts_i)
          obj_pts_demo_list.append(obj_pts_demo)
          obj_pts_list.append(obj_pts)
          human_kpts_handle_list = self.draw_keypoints(human_mapped_joints, name="human_kpts")
          obj_kpts_demo_handle_list = self.draw_keypoints(obj_pts_demo, name="object_demo_kpts", rgba=(1, 0, 0, 1))
          obj_kpts_handle_list = self.draw_keypoints(obj_pts, name="object_kpts", rgba=(0, 1, 1, 1))

        # Target Laplacian coordinates
        adj_list = get_adjacency_list(source_tetrahedra, len(source_vertices))
        target_laplacian = calculate_laplacian_coordinates(source_vertices, adj_list)

        if original:
          w_nominal_tracking = self.w_nominal_tracking_init
        else:
          w_nominal_tracking = self.w_nominal_tracking_init * np.exp(-i / self.nominal_tracking_tau)

        q, cost = self.iterate(
          q_locked=q_locked_list[i],
          q_n=q,
          q_t_last=retargeted_motions[-1],
          target_laplacian=target_laplacian,
          adj_list=adj_list,
          obj_pts_local=obj_pts_i,
          foot_sticking=foot_sticking_sequences[i],
          w_nominal_tracking=w_nominal_tracking,
          q_a_nominal=(q_nominal_list[i, self.q_a_indices] if q_nominal_list is not None else None),
          init_t=i == 0,
          n_iter=50 if i == 0 else 10,
          frame_idx=i,
        )
        if self.debug:
          robot_link_positions = self._get_robot_link_positions(q, self.laplacian_match_links.values())
          robot_kpts_handle_list = self.draw_keypoints(robot_link_positions, name="robot_kpts", rgba=(0, 1, 0, 1))

        retargeted_motions.append(q)
        if self.visualize and self.debug:
          self.scene_view.show(q)

        pbar.set_postfix(cost=cost)

    if self.debug:
      for handles in (human_kpts_handle_list, obj_kpts_demo_handle_list, obj_kpts_handle_list, robot_kpts_handle_list):
        for handle in handles:
          handle.remove()

    np.savez(dest_res_path, qpos=np.array(retargeted_motions)[1:], human_joints=human_joint_motions, fps=30, cost=cost)
    print("Saving results to path:", dest_res_path)

    if self.visualize:
      create_motion_control_sliders(
        server=self.server,
        render=self.scene_view.show,
        motion_sequence=np.asarray(retargeted_motions)[1:],
        robot_dof=self.task_constants.ROBOT_DOF,
        has_object=self.has_dynamic_object,
        initial_fps=30,
        initial_interp_mult=2,
        loop=False,
      )

    return np.array(retargeted_motions)[1:], obj_pts_demo_list, obj_pts_list, tetrahedra

  def solve_single_iteration(
    self,
    q_locked: np.ndarray,
    q_a_n_last: np.ndarray,
    q_t_last: np.ndarray,
    target_laplacian: np.ndarray,
    adj_list: list[list[int]],
    obj_pts_local: np.ndarray,
    foot_sticking: dict[str, bool],
    w_nominal_tracking: float = 0.0,
    q_a_nominal: np.ndarray | None = None,
    verbose=False,
    init_t=False,
    frame_idx: int = 0,
  ):
    """One DiffIK iteration.

    Args:
      q_locked: the locked robot and object configuration.
      q_a_n_last: the last optimized robot configuration at this time step.
      q_t_last: the robot and object configuration at the last time step.
      foot_sticking: per foot, whether it sticks to the ground.
      init_t: this is the first time step.
      frame_idx: frame index of the foot lock windows.
    """
    assert len(q_a_n_last) == self.nq_a

    # Lock the object pose and set the current robot slice to last accepted solution
    q = np.copy(q_locked)
    q[self.q_a_indices] = q_a_n_last

    # Laplacian pieces
    J_OC_dict, p_OC_dict, _ = self._calc_manipulator_jacobians(
      q, links=self.laplacian_match_links, obj_frame=(self.object_name != "ground")
    )
    robot_link_keys = list(self.laplacian_match_links.keys())
    V_r = len(robot_link_keys)
    V_o = len(obj_pts_local)
    V = V_r + V_o

    J_V = np.zeros((3 * V, self.nq_a))
    for i, key in enumerate(robot_link_keys):
      J_V[3 * i : 3 * (i + 1), :] = J_OC_dict[key]

    robot_pts_local = np.array([p_OC_dict[k] for k in robot_link_keys])
    vertices = np.vstack([robot_pts_local, obj_pts_local])  # (V x 3)

    L = calculate_laplacian_matrix(vertices, adj_list)
    if not sp.issparse(L):
      L = sp.csr_matrix(L)

    Kron = sp.kron(L, sp.eye(3, format="csr"), format="csr")
    J_L = Kron @ J_V

    lap0_vec = (L @ vertices).reshape(-1)  # (3V,)
    target_lap_vec = target_laplacian.reshape(-1)  # (3V,)

    w_v = (self.laplacian_weights * np.ones(V)).astype(float)
    sqrt_w3 = np.sqrt(np.repeat(w_v, 3))

    dqa = cp.Variable(len(self.q_a_indices), name="dqa")
    lap_var = cp.Variable(3 * V, name="laplacian")

    constraints = [cp.Constant(J_L[:, self.q_a_indices]) @ dqa - lap_var == -lap0_vec]

    # Foot constraints (sticking + foot lock window Z pinning)
    apply_foot_sticking = (self.q_a_init_idx < 12) and self.activate_foot_sticking
    apply_foot_lock = (self.q_a_init_idx < 12) and self.foot_lock.enable
    if apply_foot_sticking or apply_foot_lock:
      J_WF_dict, p_WF_dict, _ = self._calc_manipulator_jacobians(q, links=self.foot_links, obj_frame=False)

      # Foot sticking: XY stays near the previous frame position
      if apply_foot_sticking:
        _, p_WF_t_last_dict, _ = self._calc_manipulator_jacobians(q_t_last, links=self.foot_links, obj_frame=False)
        left_key = right_key = None
        for key in foot_sticking:
          if key.lower().startswith("l"):
            left_key = key
          elif key.lower().startswith("r"):
            right_key = key
        if left_key is None or right_key is None:
          raise ValueError("foot_sticking must include one left* and one right* key")

        for key, J_WF in J_WF_dict.items():
          apply_left = ("left" in key) and foot_sticking[left_key]
          apply_right = ("right" in key) and foot_sticking[right_key]
          if apply_left or apply_right:
            p_lb = p_WF_t_last_dict[key] - p_WF_dict[key] - self.foot_sticking_tolerance
            p_ub = p_lb + 2 * self.foot_sticking_tolerance  # symmetric window
            Jxy = J_WF[:2, self.q_a_indices]
            constraints += [Jxy @ dqa >= p_lb[:2], Jxy @ dqa <= p_ub[:2]]

      # Foot lock windows: Z pinned to the floor within the configured frame ranges
      if apply_foot_lock:
        for key, J_WF in J_WF_dict.items():
          z_anchor = self._is_foot_locked_in_window(key, frame_idx)
          if z_anchor is None:
            continue
          z_delta = z_anchor - p_WF_dict[key][2]
          Jz = J_WF[2, self.q_a_indices]
          constraints += [
            Jz @ dqa >= z_delta - self.foot_lock.tolerance,
            Jz @ dqa <= z_delta + self.foot_lock.tolerance,
          ]

    # Non-penetration
    Js, phis = self._update_jacobians_and_phis_from_q(q)
    for key, phi in phis.items():
      Ja_n = Js[key][self.q_a_indices]
      constraints += [Ja_n @ dqa >= -phi - self.penetration_tolerance]

    # Self-collision: new distance >= tolerance
    Js_sc, phis_sc = self._compute_self_collision_constraints(frame_idx)
    for key, phi in phis_sc.items():
      Ja_n = Js_sc[key][self.q_a_indices]
      constraints += [Ja_n @ dqa >= self._self_collision_tolerance - phi]

    if self.activate_joint_limits:
      constraints += [dqa >= (self.q_a_lb - q_a_n_last), dqa <= (self.q_a_ub - q_a_n_last)]

    # Step size (Lorentz cone)
    constraints += [cp.SOC(self.step_size, dqa)]

    obj_terms = [cp.sum_squares(cp.multiply(sqrt_w3, lap_var - target_lap_vec))]

    # Nominal tracking of selected indices
    if (w_nominal_tracking > 0) and (q_a_nominal is not None):
      idx = np.array(self.track_nominal_indices, dtype=int)
      if idx.size > 0:
        z = dqa[idx] - (q_a_nominal[idx] - q_a_n_last[idx])
        obj_terms.append(w_nominal_tracking * cp.sum_squares(z))

    Qd = np.asarray(self.Q_diag, dtype=float).reshape(-1)
    obj_terms.append(cp.sum_squares(cp.multiply(np.sqrt(Qd), dqa + q_a_n_last)))

    # Smoothness
    dqa_smooth = q_t_last[self.q_a_indices] - q_a_n_last
    obj_terms.append(self.smooth_weight * cp.sum_squares(dqa - dqa_smooth))

    problem = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)
    problem.solve(solver=cp.CLARABEL, verbose=verbose)
    if (problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)) and init_t:
      constraints = [c for c in constraints if not isinstance(c, cp.constraints.second_order.SOC)]
      problem = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)
      problem.solve(solver=cp.CLARABEL, verbose=verbose)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
      raise RuntimeError(f"CVXPY solve failed: {problem.status}")

    q_star = np.copy(q)
    q_star[self.q_a_indices] = dqa.value + q_a_n_last
    q_star[3:7] /= np.linalg.norm(q_star[3:7]) + 1e-12
    return q_star, problem.value

  def _is_foot_locked_in_window(self, foot_link_key: str, frame_idx: int) -> float | None:
    """z_floor if the foot is locked at this frame, else None."""
    key_lower = foot_link_key.lower()
    side = "left" if "left" in key_lower else "right" if "right" in key_lower else None
    if side is None:
      return None
    for i, (start, end) in enumerate(self._foot_lock_windows.get(side, ())):
      if start <= frame_idx <= end:
        return self._foot_lock_z_floors[side][i]
    return None

  def _compute_self_collision_constraints(self, frame_idx: int):
    """Jacobians and distances of the self-collision geom pairs; assumes ``mj_forward`` ran
    at the current q (``_update_jacobians_and_phis_from_q`` runs first)."""
    if not self._self_collision_enabled:
      return {}, {}
    if self._self_collision_windows is not None:
      if not any(start <= frame_idx <= end for start, end in self._self_collision_windows):
        return {}, {}

    m, d = self.robot_model, self.robot_data
    threshold = float(self.collision_detection_threshold)
    Js, phis = {}, {}
    fromto = np.zeros(6, dtype=float)

    _first_iter = self._sc_last_vis_frame != frame_idx
    if _first_iter:
      self._sc_last_vis_frame = frame_idx

    # Pairs whose bounding spheres are farther apart than the threshold cannot bind: skipped.
    pairs = np.asarray(self._self_collision_geom_pairs).reshape(-1, 2)
    gap = np.linalg.norm(d.geom_xpos[pairs[:, 0]] - d.geom_xpos[pairs[:, 1]], axis=1)
    near = gap - m.geom_rbound[pairs[:, 0]] - m.geom_rbound[pairs[:, 1]] <= threshold
    for geom_a, geom_b in pairs[near]:
      geom_a, geom_b = int(geom_a), int(geom_b)
      fromto[:] = 0.0
      dist = mujoco.mj_geomDistance(m, d, geom_a, geom_b, threshold, fromto)
      if dist <= threshold:
        key = ("self", geom_a, geom_b)
        Js[key] = self._compute_jacobian_for_contact_relative(
          m.geom(geom_a), m.geom(geom_b), self._geom_names[geom_a], self._geom_names[geom_b], fromto, dist
        )
        phis[key] = float(dist)

    if _first_iter and self.visualize:
      self._draw_self_collision_geoms()
    return Js, phis

  def iterate(
    self,
    q_locked: np.ndarray,
    q_n: np.ndarray,
    q_t_last: np.ndarray,
    target_laplacian: np.ndarray,
    adj_list: list[list[int]],
    obj_pts_local: np.ndarray,
    foot_sticking: dict[str, bool],
    w_nominal_tracking: float = 0.0,
    q_a_nominal: np.ndarray | None = None,
    init_t: bool = False,
    n_iter: int = 10,
    frame_idx: int = 0,
  ):
    """Iterate the solver until the cost stops changing (at most ``n_iter``)."""
    last_cost = np.inf
    for _ in range(n_iter):
      q_n, cost = self.solve_single_iteration(
        q_locked=q_locked,
        q_a_n_last=q_n[self.q_a_indices],
        q_t_last=q_t_last,
        target_laplacian=target_laplacian,
        adj_list=adj_list,
        obj_pts_local=obj_pts_local,
        foot_sticking=foot_sticking,
        q_a_nominal=q_a_nominal,
        w_nominal_tracking=w_nominal_tracking,
        init_t=init_t,
        frame_idx=frame_idx,
      )
      if np.isclose(cost, last_cost):
        break
      last_cost = cost
    return q_n, cost

  def _draw_self_collision_geoms(self):
    """Capsules of the self-collision geom pairs (red: first body, blue: second)."""
    if not hasattr(self, "server") or not self._self_collision_enabled:
      return
    m, d = self.robot_model, self.robot_data
    seen_geoms: set[int] = set()
    colors = [(255, 80, 80), (80, 80, 255)]
    for geom_a, geom_b in self._self_collision_geom_pairs:
      for idx, gid in enumerate([geom_a, geom_b]):
        if gid in seen_geoms:
          continue
        seen_geoms.add(gid)
        if int(m.geom_type[gid]) not in (3, 5):  # capsule, cylinder
          continue
        cyl = trimesh.creation.capsule(radius=float(m.geom_size[gid][0]), height=2 * float(m.geom_size[gid][1]), count=[16, 16])
        transform = np.eye(4)
        transform[:3, :3] = d.geom_xmat[gid].reshape(3, 3)
        transform[:3, 3] = d.geom_xpos[gid]
        cyl.apply_transform(transform)
        body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or ""
        self.server.scene.add_mesh_simple(
          f"/world/sc_geom/{body_name}_g{gid}",
          vertices=cyl.vertices.astype(np.float32),
          faces=cyl.faces.astype(np.int32),
          color=colors[idx % 2],
          opacity=0.35,
        )

  def draw_keypoints(self, p, name="keypoint", rgba=(0, 0, 1, 1)):
    """Spheres at the points ``p`` ((3,) or (N, 3))."""
    if not hasattr(self, "server"):
      return []
    sphere = trimesh.primitives.Sphere(radius=0.02)
    color = tuple(int(c * 255) for c in rgba[:3])
    opacity = float(rgba[3])
    if len(p.shape) == 1:
      return [
        self.server.scene.add_mesh_simple(
          f"/{name}", vertices=sphere.vertices, faces=sphere.faces, position=p, color=color, opacity=opacity
        )
      ]
    return [
      self.server.scene.add_batched_meshes_simple(
        f"/{name}",
        vertices=sphere.vertices,
        faces=sphere.faces,
        batched_positions=p,
        batched_wxyzs=np.tile(np.array([1, 0, 0, 0]), (p.shape[0], 1)),
        batched_colors=color,
        opacity=opacity,
      )
    ]

  def visualize_motion(
    self, human_joint_motions, obj_pts_demo, obj_pts, retargeted_motions, tetrahedra, dt=1 / 30,
    visualize_tetrahedra=False,
  ):
    """Step through a result (Enter per frame), optionally with both interaction meshes."""
    for i in range(len(human_joint_motions)):
      self.draw_keypoints(human_joint_motions[i, self.smplh_mapped_joint_indices], name="human")
      self.draw_keypoints(obj_pts_demo[i], name="object_demo", rgba=(1, 0, 0, 1))
      self.draw_keypoints(obj_pts[i], name="object", rgba=(0, 1, 0, 1))
      self.scene_view.show(retargeted_motions[i])
      robot_link_positions = self._get_robot_link_positions(retargeted_motions[i], self.laplacian_match_links.values())
      self.draw_keypoints(robot_link_positions, name="robot", rgba=(0, 1, 0, 1))
      input()
      if visualize_tetrahedra:
        self.visualize_tetrahedra(
          np.vstack([human_joint_motions[i, self.smplh_mapped_joint_indices], obj_pts_demo[i]]),
          tetrahedra[i],
          name="human_tetrahedra",
        )
        self.visualize_tetrahedra(
          np.vstack([robot_link_positions, obj_pts[i]]), tetrahedra[i], name="robot_tetrahedra", color=(0, 1, 1, 1)
        )
      else:
        time.sleep(dt)

  def visualize_tetrahedra(self, vertices, tetrahedra, name="tetrahedra", color=(0, 0, 0, 1)):
    color_255 = np.array(color[:3]) * 255
    points = []
    for tet in tetrahedra:
      for i in range(4):
        for j in range(i + 1, 4):
          points.extend([vertices[tet[i]], vertices[tet[j]]])
    points = np.array(points)
    self.server.scene.add_line_segments(
      f"/{name}", points=points, colors=np.tile(color_255, (len(points), 1)), line_width=0.01
    )

  def _compute_jacobian_for_contact_relative(self, geom1, geom2, geom1_name, geom2_name, fromto, dist):
    pos1 = fromto[:3]  # closest point on geom1
    pos2 = fromto[3:]  # closest point on geom2
    v = pos1 - pos2
    norm_v = np.linalg.norm(v)
    if norm_v > 1e-12:
      nhat_BA_W = np.sign(dist) * (v / norm_v)
    # Degenerate: points coincide; a ground side has a known normal.
    elif "ground" in geom2_name.lower():
      nhat_BA_W = np.array([0.0, 0.0, 1.0]) * (1.0 if dist >= 0 else -1.0)
    elif "ground" in geom1_name.lower():
      nhat_BA_W = np.array([0.0, 0.0, -1.0]) * (1.0 if dist >= 0 else -1.0)
    else:
      nhat_BA_W = np.array([0.0, 0.0, 0.0])
    J_bodyA = self._calc_contact_jacobian_from_point(geom1.bodyid.item(), pos1, input_world=True)
    J_bodyB = self._calc_contact_jacobian_from_point(geom2.bodyid.item(), pos2, input_world=True)
    return nhat_BA_W @ (J_bodyA - J_bodyB)

  def _prefilter_pairs_with_mj_collision(self, threshold: float):
    m, d = self.robot_model, self.robot_data
    self._geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    if not hasattr(self, "_saved_margins"):
      self._saved_margins = np.empty_like(m.geom_margin)
    self._saved_margins[:] = m.geom_margin
    m.geom_margin[:] = threshold
    # Broad and narrow phase, into d.contact
    mujoco.mj_collision(m, d)
    candidates = set()
    for k in range(d.ncon):
      c = d.contact[k]
      g1, g2 = int(c.geom1), int(c.geom2)
      if g1 < 0 or g2 < 0:
        continue
      candidates.add((min(g1, g2), max(g1, g2)))
    m.geom_margin[:] = self._saved_margins
    return candidates

  def _update_jacobians_and_phis_from_q(self, q: np.ndarray):
    self.robot_data.qpos[:] = q
    mujoco.mj_forward(self.robot_model, self.robot_data)

    m, d = self.robot_model, self.robot_data
    threshold = float(self.collision_detection_threshold)

    # 1) Fast prefilter via mj_collision with temporary margins
    candidates = self._prefilter_pairs_with_mj_collision(threshold)

    Js, phis = {}, {}
    fromto = np.zeros(6, dtype=float)
    contype, conaff = m.geom_contype, m.geom_conaffinity

    def masks_ok(g1, g2):
      if contype[g1] == 0 and conaff[g1] == 0:
        return False
      if contype[g2] == 0 and conaff[g2] == 0:
        return False
      if self.object_name in self._geom_names[g1] and "ground" in self._geom_names[g2]:
        return False
      if "ground" in self._geom_names[g1] and self.object_name in self._geom_names[g2]:
        return False
      return (
        self.object_name in self._geom_names[g1]
        or self.object_name in self._geom_names[g2]
        or "ground" in self._geom_names[g1]
        or "ground" in self._geom_names[g2]
      )

    # 2) Precise distance only on candidates (early exit at threshold)
    for g1, g2 in candidates:
      if not masks_ok(g1, g2):
        continue
      fromto[:] = 0.0
      dist = mujoco.mj_geomDistance(m, d, g1, g2, threshold, fromto)
      if dist <= threshold:
        Js[(g1, g2)] = self._compute_jacobian_for_contact_relative(
          m.geom(g1), m.geom(g2), self._geom_names[g1], self._geom_names[g2], fromto, dist
        )
        phis[(g1, g2)] = float(dist)
    return Js, phis

  def _build_transform_qdot_to_qvel_fast(self, use_world_omega=True):
    """T(q) (nv x nq) with v = T(q) @ qdot: free joints map the quaternion rate to the
    world (or body) angular velocity, hinges are the identity."""
    nq, nv = self.robot_model.nq, self.robot_model.nv
    T = np.zeros((nv, nq), dtype=float)

    # Cast joint types to int: pybind11 enum equality with NumPy scalars is not symmetric.
    free_joint_type = int(mujoco.mjtJoint.mjJNT_FREE)
    ball_joint_type = int(mujoco.mjtJoint.mjJNT_BALL)
    scalar_joint_types = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}

    def get_e_world(qw, qx, qy, qz):
      return np.array([[-qx, qw, qz, -qy], [-qy, -qz, qw, qx], [-qz, qy, -qx, qw]])

    def get_e_body(qw, qx, qy, qz):
      return np.array([[-qx, qw, -qz, qy], [-qy, qz, qw, -qx], [-qz, -qy, qx, qw]])

    E_fn = get_e_world if use_world_omega else get_e_body

    # Robot root: the first joint
    assert int(self.robot_model.jnt_type[0]) == free_joint_type
    qadr1 = int(self.robot_model.jnt_qposadr[0])
    dadr1 = int(self.robot_model.jnt_dofadr[0])
    qw, qx, qy, qz = self.robot_data.qpos[qadr1 + 3 : qadr1 + 7]
    T[dadr1 : dadr1 + 3, qadr1 : qadr1 + 3] = np.eye(3)
    T[dadr1 + 3 : dadr1 + 6, qadr1 + 3 : qadr1 + 7] = 2.0 * E_fn(qw, qx, qy, qz)

    if self.has_dynamic_object:
      # Object: the second free joint
      free_joints = [j for j in range(self.robot_model.njnt) if int(self.robot_model.jnt_type[j]) == free_joint_type]
      assert len(free_joints) >= 2, "Expected two FREE joints (robot + object)."
      qadr2 = int(self.robot_model.jnt_qposadr[free_joints[1]])
      dadr2 = int(self.robot_model.jnt_dofadr[free_joints[1]])
      qw, qx, qy, qz = self.robot_data.qpos[qadr2 + 3 : qadr2 + 7]
      T[dadr2 : dadr2 + 3, qadr2 : qadr2 + 3] = np.eye(3)
      T[dadr2 + 3 : dadr2 + 6, qadr2 + 3 : qadr2 + 7] = 2.0 * E_fn(qw, qx, qy, qz)

    for j in range(1, self.robot_model.njnt):
      jt = int(self.robot_model.jnt_type[j])
      if jt in scalar_joint_types:
        T[self.robot_model.jnt_dofadr[j], self.robot_model.jnt_qposadr[j]] = 1.0
      elif jt == ball_joint_type:
        raise NotImplementedError("BALL joint block not implemented.")
    return T

  def _calc_contact_jacobian_from_point(self, body_idx: int, p_body: np.ndarray, input_world=False):
    """Translational Jacobian (3 x nq) of a body point: v_point_world = J @ qdot."""
    p_body = np.asarray(p_body, dtype=float).reshape(3)
    mujoco.mj_forward(self.robot_model, self.robot_data)
    R_WB = self.robot_data.xmat[body_idx].reshape(3, 3)
    p_WB = self.robot_data.xpos[body_idx]
    if input_world:
      p_W = p_body.astype(np.float64).reshape(3, 1)
    else:
      p_W = (p_WB + R_WB @ p_body).astype(np.float64).reshape(3, 1)
    Jp = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
    Jr = np.zeros((3, self.robot_model.nv), dtype=np.float64, order="C")
    mujoco.mj_jac(self.robot_model, self.robot_data, Jp, Jr, p_W, int(body_idx))
    return Jp @ self._build_transform_qdot_to_qvel_fast()

  def _calc_manipulator_jacobians(self, q: np.ndarray, links: dict[str, str], obj_frame: bool = False):
    """Positions and Jacobians of the link origins, in the world or the object frame."""
    J_XC_dict = {}
    p_XC_dict = {}
    if obj_frame:
      if self.has_dynamic_object:
        obj_quat = q[-4:]
        obj_pos = q[-7:-4]
        obj_rot = Rotation.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]]).as_matrix()
      else:
        obj_rot = np.eye(3)
        obj_pos = np.zeros(3)
      obj_rot_inv = obj_rot.T

    self.robot_data.qpos[:] = q.copy()
    mujoco.mj_forward(self.robot_model, self.robot_data)

    for name, link_name in links.items():
      body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)
      J = self._calc_contact_jacobian_from_point(body_id, np.zeros(3))
      pos_world = self.robot_data.xpos[body_id]
      if obj_frame:
        p_XC = obj_rot_inv @ (pos_world - obj_pos)
        J_XC = obj_rot_inv @ J
      else:
        p_XC = pos_world
        J_XC = J
      J_XC_dict[name] = np.array(J_XC[:, self.q_a_indices], dtype=float, copy=True)
      p_XC_dict[name] = np.array(p_XC, dtype=float, copy=True)

    P_WO = {"position": obj_pos, "rotation": obj_rot} if obj_frame else None
    return J_XC_dict, p_XC_dict, P_WO

  def _get_robot_link_positions(self, q, link_names):
    """World positions of the given bodies at configuration q."""
    if q.shape != self.robot_data.qpos.shape:
      self.robot_data.qpos = q[:-7]  # without the object
    else:
      self.robot_data.qpos = q
    mujoco.mj_forward(self.robot_model, self.robot_data)
    positions = []
    for link_name in link_names:
      body_id = mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, link_name)
      if body_id == -1:
        raise ValueError(f"Body {link_name} not found in Mujoco model")
      positions.append(self.robot_data.xpos[body_id].copy())
    return np.array(positions)
