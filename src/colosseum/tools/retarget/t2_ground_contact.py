"""T2 ground correction of a SOMA clip: no foot below the floor, stance feet anchored where
the source says the foot is down (native SOMA contacts), solved with OSQP (installed
with cvxpy)."""
from __future__ import annotations

import mujoco
import numpy as np
from scipy import sparse

LEG_JOINT_NAMES = (
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)
FLOOR_TOLERANCE = 1e-7
ANCHOR_TOLERANCE = 1e-6
# Scaled-step convergence (<= 0.1 um root, 2 urad joints): tighter stalls long clips that
# already meet the floor and anchor tolerances.
STEP_TOLERANCE = 1e-5


def sole_geometry(model):
  bodies, points, radii = [], [], []
  for side in ("left", "right"):
    body = model.body(side + "_ankle_roll_link").id
    box = model.geom(side + "_ankle_collision")
    if box.type[0] != mujoco.mjtGeom.mjGEOM_BOX or box.bodyid[0] != body:
      raise ValueError("Expected active T2 foot collision box on the ankle-roll body")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, box.quat)
    rotation = rotation.reshape(3, 3)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * box.size
    local = corners @ rotation.T + box.pos
    for number in range(1, 5):
      capsule = model.geom(f"{side}_foot{number}_collision")
      if capsule.type[0] != mujoco.mjtGeom.mjGEOM_CAPSULE or capsule.bodyid[0] != body:
        raise ValueError("Expected T2 sole capsules in the same foot frame")
      axis = np.zeros(3)
      mujoco.mju_rotVecQuat(axis, np.array([0., 0., 1.]), capsule.quat)
      for sign in (-1, 1):
        endpoint = capsule.pos + sign * capsule.size[1] * axis
        endpoint_in_box = rotation.T @ (endpoint - box.pos)
        if np.any(np.abs(endpoint_in_box) + capsule.size[0] > box.size + 1e-12):
          raise ValueError("Ground box does not enclose a sole capsule; update geometry constraints explicitly")
    bodies.append(body)
    points.append(local)
    radii.append(np.zeros(8))
  return bodies, np.array(points), np.array(radii)


def sole_world(model, data, geometry):
  bodies, points, radii = geometry
  world = np.array([
    points[side] @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
    for side, body in enumerate(bodies)
  ])
  return world, world[:, :, 2] - radii


def contact_context(model, qpos, fps, geometry):
  data = mujoco.MjData(model)
  tracks = []
  for pose in qpos:
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    points, heights = sole_world(model, data, geometry)
    tracks.append(points)
  world = np.array(tracks)
  return world, world[:, :, :, 2].argmin(axis=2), None

def project_frame(model, pose, geometry, world, lowest, stance, previous, source_frame=None):
  import osqp

  data = mujoco.MjData(model)
  joint_ids = [model.joint(name).id for name in LEG_JOINT_NAMES]
  addresses = np.array([0, 1, 2, *[int(model.jnt_qposadr[j]) for j in joint_ids]])
  dofs = np.array([0, 1, 2, *[int(model.jnt_dofadr[j]) for j in joint_ids]])
  bounds = [(None, None), (None, None), (None, None), *[
    (float(model.jnt_range[j, 0] - pose[model.jnt_qposadr[j]]),
     float(model.jnt_range[j, 1] - pose[model.jnt_qposadr[j]]))
    for j in joint_ids
  ]]
  scales = np.array([0.01, 0.01, 0.03, *([0.2] * 12)])
  bounds = [(None if lower is None else lower / scales[i], None if upper is None else upper / scales[i])
            for i, (lower, upper) in enumerate(bounds)]
  active = [(side, int(lowest[side])) for side in range(2) if stance[side]]
  anchor_targets = np.array([
    [world[side, point, 0], world[side, point, 1],
     geometry[2][side, point] + (1.0 - stance[side]) * max(0.0, world[side, point, 2] - geometry[2][side, point])]
    for side, point in active
  ])
  floor_rows = np.ones((2, 8), dtype=bool)
  for side, point in active:
    floor_rows[side, point] = False
  cache = {"x": None}

  def state(delta):
    if cache["x"] is not None and np.array_equal(cache["x"], delta):
      return cache
    data.qpos[:] = pose
    data.qpos[addresses] += delta * scales
    mujoco.mj_forward(model, data)
    points, heights = sole_world(model, data, geometry)
    jacobians = np.empty((2, 8, 3, len(addresses)))
    for side, body in enumerate(geometry[0]):
      for point in range(8):
        jacobian = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jacobian, None, points[side, point], body)
        jacobians[side, point] = jacobian[:, dofs]
    cache.update(x=delta.copy(), points=points, heights=heights, jacobians=jacobians)
    return cache

  def floor(delta):
    return state(delta)["heights"][floor_rows]

  def floor_jacobian(delta):
    return state(delta)["jacobians"][:, :, 2, :][floor_rows] * scales

  if active:
    def anchors(delta):
      value = state(delta)
      return np.array([value["points"][s, p] for s, p in active]).ravel() - anchor_targets.ravel()

    def anchors_jacobian(delta):
      value = state(delta)
      return np.array([value["jacobians"][s, p] for s, p in active]).reshape(-1, len(addresses)) * scales

  initial = previous.copy()
  for index, (lower, upper) in enumerate(bounds):
    initial[index] = np.clip(initial[index], -np.inf if lower is None else lower,
                             np.inf if upper is None else upper)
  current = initial.copy()
  converged = False
  lower_bounds = np.array([-np.inf if lower is None else lower for lower, upper in bounds])
  upper_bounds = np.array([np.inf if upper is None else upper for lower, upper in bounds])
  for outer in range(100):
    floor_matrix = floor_jacobian(current)
    blocks = [floor_matrix]
    lower = [-floor(current) + floor_matrix @ current]
    upper = [np.full(len(lower[0]), np.inf)]
    if active:
      anchor_matrix = anchors_jacobian(current)
      anchor_bound = -anchors(current) + anchor_matrix @ current
      blocks.append(anchor_matrix)
      lower.append(anchor_bound)
      upper.append(anchor_bound)
    blocks.append(np.eye(len(addresses)))
    lower.append(lower_bounds)
    upper.append(upper_bounds)
    solver = osqp.OSQP()
    solver.setup(
      P=sparse.eye(len(addresses), format="csc") * 2.1,
      q=-0.1 * previous,
      A=sparse.csc_matrix(np.vstack(blocks)),
      l=np.concatenate(lower), u=np.concatenate(upper),
      eps_abs=1e-11, eps_rel=1e-11, max_iter=10000,
      polishing=True, verbose=False,
    )
    solved = solver.solve(raise_error=True)
    if solved.info.status_val != 1:
      raise RuntimeError(f"OSQP failed at source frame {source_frame}, SQP iteration {outer}: {solved.info.status}")
    candidate = solved.x
    floor_error = max(0.0, -float(state(candidate)["heights"].min()))
    anchor_error = float(np.max(np.abs(anchors(candidate)))) if active else 0.0
    step = float(np.max(np.abs(candidate - current)))
    current = candidate
    if floor_error <= FLOOR_TOLERANCE and anchor_error <= ANCHOR_TOLERANCE and step <= STEP_TOLERANCE:
      converged = True
      break
  # Out of iterations but feasible: only the smoothing optimum is still settling.
  if not converged and not (floor_error <= FLOOR_TOLERANCE and anchor_error <= ANCHOR_TOLERANCE):
    raise RuntimeError(f"Sequential QP did not converge at source frame {source_frame}: floor={floor_error}, anchor={anchor_error}, step={step}")
  if not np.isfinite(current).all():
    raise ValueError("Nonfinite contact projection")
  corrected = pose.copy()
  corrected[addresses] += current * scales
  return corrected, current, {"minimum_sole_m": float(state(current)["heights"].min()),
                              "anchor_error_m": anchor_error, "iterations": outer + 1}


def seed_motion(model, qpos, fps, contact_weights):
  if model.nq != 38 or qpos.ndim != 2 or qpos.shape[1] != 38 or len(qpos) < 2:
    raise ValueError("Expected complete canonical T2 motion")
  if not np.isfinite(qpos).all() or not np.isfinite(fps) or fps <= 0:
    raise ValueError("Invalid T2 input")
  geometry = sole_geometry(model)
  world, lowest, unused = contact_context(model, qpos, fps, geometry)
  if contact_weights.shape != (len(qpos), 2) or not np.isfinite(contact_weights).all() or np.any(contact_weights < 0) or np.any(contact_weights > 1):
    raise ValueError('Invalid native source contact weights')
  stance = contact_weights
  output = np.empty_like(qpos)
  previous = np.zeros(15)
  records = []
  for frame in range(len(qpos)):
    output[frame], previous, record = project_frame(
      model, qpos[frame], geometry, world[frame], lowest[frame], stance[frame], previous, frame,
    )
    record["source_frame"] = frame
    records.append(record)
    if frame % 240 == 0:
      print(f"Constrained source frame {frame}/{len(qpos)}", flush=True)
  return output, {
    "solver": "Explicit sequential QP with OSQP; actual T2 foot-box inequalities and native source-contact point XYZ equalities",
    "stance_method": "Native SOMA source ankle/toe contact weights with original ramps; no contact-force claim",
    "pose_scales": {"root_z_m": 0.03, "leg_joint_rad": 0.2},
    "temporal_delta_weight": 0.05,
    "floor_tolerance_m": FLOOR_TOLERANCE, "anchor_tolerance_m": ANCHOR_TOLERANCE,
    "modified_coordinates": ["root_x", "root_y", "root_z", *LEG_JOINT_NAMES],
    "frames": records,
  }

def refine_trajectory(model, original, seeded, fps, contact_weights, acceleration_weight=0.001):
  import osqp

  count = len(original)
  geometry = sole_geometry(model)
  world, lowest, unused = contact_context(model, original, fps, geometry)
  joints = [model.joint(name).id for name in LEG_JOINT_NAMES]
  addresses = np.array([0, 1, 2, *[int(model.jnt_qposadr[j]) for j in joints]])
  dofs = np.array([0, 1, 2, *[int(model.jnt_dofadr[j]) for j in joints]])
  scales = np.array([0.01, 0.01, 0.03, *([0.2] * 12)])
  width = len(addresses)
  current = (seeded[:, addresses] - original[:, addresses]) / scales
  lower_bounds = np.full((count, width), -np.inf)
  upper_bounds = np.full((count, width), np.inf)
  lower_bounds[:, 3:] = (model.jnt_range[joints, 0] - original[:, addresses[3:]]) / scales[3:]
  upper_bounds[:, 3:] = (model.jnt_range[joints, 1] - original[:, addresses[3:]]) / scales[3:]
  difference = sparse.diags([-np.ones(count - 1), np.ones(count - 1)], [0, 1], shape=(count - 1, count), format="csc")
  gradient = sparse.lil_matrix((count, count))
  gradient[0, 0], gradient[0, 1] = -fps, fps
  gradient[-1, -2], gradient[-1, -1] = -fps, fps
  for frame in range(1, count - 1):
    gradient[frame, frame - 1] = -0.5 * fps
    gradient[frame, frame + 1] = 0.5 * fps
  second = gradient.tocsc() @ gradient.tocsc()
  root_selection = np.zeros((3, width))
  root_selection[0, 0], root_selection[1, 1], root_selection[2, 2] = scales[:3]
  acceleration_operator = sparse.kron(second, sparse.csc_matrix(root_selection), format="csc")
  base_acceleration = np.asarray(second @ original[:, :3]).ravel()
  hessian = (
    2.0 * sparse.eye(count * width, format="csc")
    + 0.1 * sparse.kron(difference.T @ difference, sparse.eye(width), format="csc")
    + 2.0 * acceleration_weight * (acceleration_operator.T @ acceleration_operator)
  )
  linear = np.asarray(2.0 * acceleration_weight * (acceleration_operator.T @ base_acceleration)).ravel()
  data = mujoco.MjData(model)

  def constraint_blocks(values, build_jacobians):
    blocks, lower, upper = [], [], []
    minimum = np.inf
    maximum_anchor_error = 0.0
    for frame in range(count):
      data.qpos[:] = original[frame]
      data.qpos[addresses] += values[frame] * scales
      mujoco.mj_forward(model, data)
      points, heights = sole_world(model, data, geometry)
      minimum = min(minimum, float(heights.min()))
      active = [(side, int(lowest[frame, side])) for side in range(2) if contact_weights[frame, side] > 0]
      floor_rows = np.ones((2, 8), dtype=bool)
      anchor_errors = []
      for side, point in active:
        floor_rows[side, point] = False
        target = world[frame, side, point].copy()
        target[2] = geometry[2][side, point] + (1.0 - contact_weights[frame, side]) * max(0.0, target[2] - geometry[2][side, point])
        error = points[side, point] - target
        anchor_errors.append(error)
        maximum_anchor_error = max(maximum_anchor_error, float(np.abs(error).max()))
      if build_jacobians:
        jacobian = np.empty((2, 8, 3, width))
        for side, body in enumerate(geometry[0]):
          for point in range(8):
            full = np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, full, None, points[side, point], body)
            jacobian[side, point] = full[:, dofs] * scales
        floor_matrix = jacobian[:, :, 2, :][floor_rows]
        floor_bound = floor_matrix @ values[frame] - heights[floor_rows]
        matrices = [floor_matrix]
        lows = [floor_bound]
        highs = [np.full(len(floor_bound), np.inf)]
        if active:
          anchor_matrix = np.array([jacobian[s, p] for s, p in active]).reshape(-1, width)
          anchor_bound = anchor_matrix @ values[frame] - np.asarray(anchor_errors).ravel()
          matrices.append(anchor_matrix)
          lows.append(anchor_bound)
          highs.append(anchor_bound)
        blocks.append(sparse.csc_matrix(np.vstack(matrices)))
        lower.append(np.concatenate(lows))
        upper.append(np.concatenate(highs))
    if not build_jacobians:
      return minimum, maximum_anchor_error
    return blocks, lower, upper, minimum, maximum_anchor_error

  for outer in range(160):
    blocks, lower, upper, minimum, anchor_error = constraint_blocks(current, True)
    matrix = sparse.vstack([sparse.block_diag(blocks, format="csc"), sparse.eye(count * width, format="csc")], format="csc")
    solver = osqp.OSQP()
    solver.setup(
      P=sparse.triu(hessian, format="csc"), q=linear, A=matrix,
      l=np.concatenate([*lower, lower_bounds.ravel()]),
      u=np.concatenate([*upper, upper_bounds.ravel()]),
      eps_abs=1e-11, eps_rel=1e-11, max_iter=100000,
      polishing=True, verbose=False,
    )
    solver.warm_start(x=current.ravel())
    solved = solver.solve(raise_error=True)
    if solved.info.status_val != 1:
      raise RuntimeError(f"Trajectory OSQP failed at iteration {outer}: {solved.info.status}")
    candidate = solved.x.reshape(count, width)
    minimum, anchor_error = constraint_blocks(candidate, False)
    step = float(np.abs(candidate - current).max())
    current = candidate
    print(f"Whole-clip SQP iteration {outer}: floor={minimum:.3g}, anchor={anchor_error:.3g}, step={step:.3g}", flush=True)
    feasible = minimum >= -FLOOR_TOLERANCE and anchor_error <= ANCHOR_TOLERANCE
    # Out of iterations but feasible: only the smoothing optimum is still settling.
    if feasible and (step <= STEP_TOLERANCE or outer == 159):
      output = original.copy()
      output[:, addresses] += current * scales
      return output, {"whole_clip_sqp_iterations": outer + 1, "acceleration_weight": acceleration_weight, "temporal_first_difference_weight": 0.05, "minimum_ground_box_m": minimum, "maximum_anchor_error_m": anchor_error}
  raise RuntimeError("Whole-clip contact SQP did not converge; no output accepted")


def validate_solution(model, original, corrected, fps, contact_weights, contact_points=None):
  if model.nq != 38 or model.nv != 37 or original.shape != corrected.shape:
    raise ValueError("T2 motion/model contract mismatch")
  if original.ndim != 2 or original.shape[1] != 38 or len(original) < 2:
    raise ValueError("Expected a complete canonical T2 motion")
  if not np.isfinite(original).all() or not np.isfinite(corrected).all():
    raise ValueError("Nonfinite motion")
  if not np.isfinite(fps) or fps <= 0:
    raise ValueError("Invalid frame rate")
  if contact_weights.shape != (len(original), 2) or not np.isfinite(contact_weights).all():
    raise ValueError("Invalid source contact array")
  if np.any(contact_weights < 0) or np.any(contact_weights > 1):
    raise ValueError("Source contact weights outside [0,1]")
  unchanged = np.ones(38, dtype=bool)
  unchanged[:3] = False
  unchanged[[int(model.jnt_qposadr[model.joint(name).id]) for name in LEG_JOINT_NAMES]] = False
  if not np.array_equal(original[:, unchanged], corrected[:, unchanged]):
    raise ValueError("Root orientation or upper-body joints changed")
  if not np.allclose(np.linalg.norm(corrected[:, 3:7], axis=1), 1.0, atol=1e-4):
    raise ValueError("Non-unit root quaternion")
  limits = model.jnt_range[1:]
  excess = np.maximum(limits[:, 0] - corrected[:, 7:], corrected[:, 7:] - limits[:, 1])
  if np.any(excess > 1e-5):
    raise ValueError("Corrected T2 joint limits violated")
  geometry = sole_geometry(model)
  original_world, indices, unused = contact_context(model, original, fps, geometry)
  if contact_points is not None:
    indices = np.asarray(contact_points)
    if indices.shape != (len(original), 2) or indices.dtype.kind not in "iu":
      raise ValueError("Invalid source material-point indices")
    if np.any(indices < 0) or np.any(indices >= 8):
      raise ValueError("Source material-point index outside the foot box")
  corrected_world, unused_indices, unused = contact_context(model, corrected, fps, geometry)
  frame = np.arange(len(original))[:, None]
  side = np.arange(2)[None, :]
  target = original_world[frame, side, indices].copy()
  target[:, :, 2] = (1 - contact_weights) * np.maximum(target[:, :, 2], 0)
  active = contact_weights > 0
  error = np.abs(corrected_world[frame, side, indices][active] - target[active])
  anchor_error = float(error.max()) if error.size else 0.0
  minimum = float(corrected_world[:, :, :, 2].min())
  if minimum < -FLOOR_TOLERANCE or anchor_error > ANCHOR_TOLERANCE:
    raise ValueError(f"Ground/contact verification failed: {minimum=}, {anchor_error=}")
  acceleration = np.gradient(np.gradient(corrected[:, :3], 1 / fps, axis=0), 1 / fps, axis=0)
  return {
    "frames": len(corrected), "fps": fps, "mujoco": mujoco.__version__,
    "source_contact_point_indices": indices.tolist(),
    "minimum_ground_box_m": minimum, "maximum_anchor_error_m": anchor_error,
    "joint_limit_samples": int(np.sum(excess > 1e-5)),
    "root_xy_delta_max_m": float(np.linalg.norm(corrected[:, :2] - original[:, :2], axis=1).max()),
    "root_z_delta_min_max_m": [float((corrected[:, 2] - original[:, 2]).min()), float((corrected[:, 2] - original[:, 2]).max())],
    "max_joint_delta_rad": float(np.abs(corrected[:, 7:] - original[:, 7:]).max()),
    "peak_root_3d_acceleration_m_s2": float(np.linalg.norm(acceleration, axis=1).max()),
    "peak_joint_speed_rad_s": float(np.abs(np.gradient(corrected[:, 7:], 1 / fps, axis=0)).max()),
  }


def correct_motion(model, qpos, fps, contact_weights):
  import time
  import osqp

  # MuJoCo 3.8.1 (the motions' build) and 4.0.1 give identical solutions.
  if osqp.__version__ != "1.1.3" or mujoco.__version__ != "4.0.1":
    raise ValueError("Ground solver requires the locked retarget environment: OSQP 1.1.3, MuJoCo 4.0.1")
  validate_solution_input = qpos.copy()
  # Validate the input contract before either solve; floor constraints apply to the result.
  if qpos.ndim != 2 or qpos.shape != (len(contact_weights), 38):
    raise ValueError("Canonical T2/source-contact shape mismatch")
  if contact_weights.shape != (len(qpos), 2):
    raise ValueError("Expected left/right source-contact weights")
  began = time.perf_counter()
  seeded, seed_report = seed_motion(model, qpos, fps, contact_weights)
  corrected, refinement = refine_trajectory(model, qpos, seeded, fps, contact_weights)
  report = validate_solution(model, qpos, corrected, fps, contact_weights)
  if not np.array_equal(qpos, validate_solution_input):
    raise ValueError("Ground solver modified its input")
  report.update(
    runtime_s=time.perf_counter() - began,
    solver="OSQP 1.1.3 sequential QP, followed by one whole-clip trajectory SQP",
    source_contacts="Native SOMA ankle/toe weights with their original ramps",
    settings={"floor_tolerance_m": FLOOR_TOLERANCE, "anchor_tolerance_m": ANCHOR_TOLERANCE,
              "step_tolerance": STEP_TOLERANCE, "seed_outer_iterations": 100, "trajectory_outer_iterations": 160,
              "osqp_absolute_tolerance": 1e-11, "osqp_relative_tolerance": 1e-11,
              "root_xyz_scales_m": [0.01, 0.01, 0.03], "leg_scale_rad": 0.2,
              "correction_first_difference_weight": 0.05, "root_acceleration_weight": 0.001},
    seed_frames=seed_report["frames"], refinement=refinement,
  )
  return corrected, report


def main():
  """``--input`` npz (qpos, fps, weights) -> ``--output`` npz (corrected qpos, json report)."""
  import argparse
  import json
  from pathlib import Path

  parser = argparse.ArgumentParser(description=__doc__)
  for name in ["input", "xml", "output"]:
    parser.add_argument("--" + name, type=Path, required=True)
  args = parser.parse_args()
  model = mujoco.MjModel.from_xml_path(str(args.xml))
  with np.load(args.input) as data:
    qpos, fps, weights = data["qpos"], float(data["fps"]), data["weights"]
  corrected, report = correct_motion(model, qpos, fps, weights)
  np.savez(args.output, qpos=corrected, report=json.dumps(report))
  print(json.dumps({key: report[key] for key in ["frames", "minimum_ground_box_m", "maximum_anchor_error_m", "runtime_s"]}))


if __name__ == "__main__":
  main()
