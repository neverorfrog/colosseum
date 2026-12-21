# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""Generalized-coordinate state representation for the SuperMimic world model."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  subtract_frame_transforms,
)

from colosseum.algorithm.supermimic.utils import (
  compute_gencoord_state,
  decompose_rep_state,
  extract_action_scale_offset,
  infer_num_joints_from_state_dim,
  quat_integrate,
  quat_to_rot6d,
  rep_state_dim_from_num_joints,
  tracking_reward,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.tracking.mdp.commands import MotionLoader
  from mjlab.utils.forward_kinematics import ForwardKinematics

  from colosseum.algorithm.supermimic.sim_context import SimContext

# Strided future reference window: 10 frames spaced by 5 steps (0.0..0.9 s at 50 Hz).
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
GOAL_REL_POS_DIM = 3 * NUM_GOAL_FRAMES
GOAL_REL_ORI_DIM = 6 * NUM_GOAL_FRAMES

PROPRIO_NOISE_HALF_WIDTHS: dict[str, float] = {
  "projected_gravity": 0.05,
  "base_ang_vel": 0.2,
  "joint_pos": 0.01,
  "joint_vel": 0.5,
  "actions": 0.0,
}


def actor_goal_dim(num_goals: int) -> int:
  """Actor goal dim (``wm_goal`` minus world-model-only ``rel_pos_b``)."""
  return num_goals - GOAL_REL_POS_DIM


def _root_loss_blocks(aux_state: torch.Tensor) -> dict[str, torch.Tensor]:
  rot = matrix_from_quat(aux_state[..., 3:7]).flatten(-2, -1)
  return {"root_pos": aux_state[..., :3], "root_ori": rot * math.sqrt(0.5)}


def goal_window_indices(
  motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
  """Clamped strided future indices ``[t, t+stride, ..., t+(N-1)*stride]``, ``(E, N)``."""
  clip = torch.searchsorted(motion.motion_ends, motion_times, right=True)
  clip = clip.clamp(max=motion.motion_ends.numel() - 1)
  last_valid = motion.motion_ends[clip] - 1
  offsets = (
    torch.arange(NUM_GOAL_FRAMES, device=motion_times.device) * GOAL_FRAME_STRIDE
  )
  return torch.minimum(motion_times[:, None] + offsets, last_valid[:, None])


def motion_goal_window(
  motion: MotionLoader, motion_times: torch.Tensor
) -> torch.Tensor:
  """Windowed joint targets ``(E, N * 2J)``: per frame ``[joint_pos(J), joint_vel(J)]``."""
  idx = goal_window_indices(motion, motion_times)
  frames = torch.cat([motion.joint_pos[idx], motion.joint_vel[idx]], dim=-1)
  return frames.reshape(frames.shape[0], -1)


def motion_anchor_window(
  motion: MotionLoader, motion_times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Motion anchor world pose ``(pos (E, N, 3), quat (E, N, 4))`` over the goal window."""
  idx = goal_window_indices(motion, motion_times)
  return motion.root_pos_w[idx], motion.root_quat_w[idx]


def assemble_anchor_window(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-frame motion anchor relative to the robot root: ``(rel_pos, rel_ori_rot6d)``."""
  num_envs, num_frames = target_pos.shape[:2]
  rp = root_pos[:, None, :].expand(num_envs, num_frames, 3).reshape(-1, 3)
  rq = root_quat[:, None, :].expand(num_envs, num_frames, 4).reshape(-1, 4)
  rel_pos, rel_ori_w = subtract_frame_transforms(
    rp, rq, target_pos.reshape(-1, 3), target_quat.reshape(-1, 4)
  )
  return rel_pos.reshape(num_envs, -1), quat_to_rot6d(rel_ori_w).reshape(num_envs, -1)


def _assemble_goal(
  content: torch.Tensor,
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  rel_pos, rel_ori = assemble_anchor_window(
    root_pos, root_quat, target_pos, target_quat
  )
  wm_goal = torch.cat([content, rel_pos, rel_ori], dim=-1)
  actor_goal = torch.cat([content, rel_ori], dim=-1)
  return wm_goal, actor_goal


class GenCoordRepresentation(nn.Module):
  """Generalized-coordinate representation with analytic semi-implicit integration.

  Full state: ``[root_pos(3), root_quat(4), qj(J), root_lin_vel(3), root_ang_vel(3), vj(J)]``
  Rep state:  ``[z(1), g_b(3), v_b(3), w_b(3), qj(J), vj(J)]``
  Prediction: ``[dv_b(3), dw_b(3), dvj(J)]`` in the current root frame.
  """

  LOSS_WEIGHT_CONFIG: dict[str, str] = {
    "root_pos": "nominal_error_root_pose_pos",
    "root_ori": "nominal_error_root_pose_ori",
    "joint_pos": "nominal_error_joint_pos",
    "joint_vel": "nominal_error_joint_vel",
  }

  def __init__(
    self,
    num_joints: int,
    default_joint_pos: torch.Tensor,
    *,
    num_actions: int,
    dt: float,
    decimation: int,
    actor_obs_mode: Literal["rep_state", "proprio"] = "rep_state",
    action_rate_weight: float = 0.1,
    joint_limit_weight: float = 2.0,
  ):
    super().__init__()
    self.num_joints = num_joints
    self.full_state_dim = 13 + 2 * num_joints
    self.rep_state_dim = rep_state_dim_from_num_joints(num_joints)
    self.prediction_dim = 6 + num_joints
    self.actor_obs_mode: Literal["rep_state", "proprio"] = actor_obs_mode
    self.dt = dt
    self.substep_coeff = (decimation + 1) / (2 * decimation)
    self.action_rate_weight = action_rate_weight
    self.joint_limit_weight = joint_limit_weight
    self._waist_ref_weight = 0.0
    self._waist_default_weight = 0.0
    self._stand_vel_weight = 0.0
    self._stand_pos_weight = 0.0
    self._stand_vel_scales = (0.15, 0.35)
    self._stand_pos_scales = (0.15, 0.35)
    self._action_acc_weight = 0.0
    self._dof_acc_weight = 0.0
    self._torque_weight = 0.0
    self._fall_weight = 0.0
    self._ee_weight, self._ee_std, self._ee_top_offset = 0.0, 0.1, 0.5
    self.register_buffer("_default_joint_pos", default_joint_pos.clone(), persistent=False)
    empty_ids = torch.empty(0, dtype=torch.long, device=default_joint_pos.device)
    self.register_buffer("_waist_ref_ids", empty_ids.clone(), persistent=False)
    self.register_buffer("_waist_default_ids", empty_ids.clone(), persistent=False)
    self.register_buffer("_stand_vel_ids", empty_ids.clone(), persistent=False)
    self.register_buffer("_stand_pos_ids", empty_ids.clone(), persistent=False)
    self.register_buffer("_dof_acc_ids", empty_ids.clone(), persistent=False)
    self.register_buffer("_ee_ids", empty_ids.clone(), persistent=False)
    if actor_obs_mode == "proprio":
      self.register_buffer(
        "_proprio_noise_bounds",
        self.proprio_noise_bounds(num_actions, default_joint_pos.device),
        persistent=False,
      )
    self.fk: ForwardKinematics
    self._soft_joint_pos_limits: torch.Tensor
    self._encoder_bias: tuple[slice, SimContext] | None = None
    self._assemble_goal = (
      torch.compile(_assemble_goal)
      if default_joint_pos.is_cuda
      else _assemble_goal
    )

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    self._soft_joint_pos_limits = env.scene["robot"].data.soft_joint_pos_limits[0]
    self.fk = env.command_manager.get_term("motion").motion.fk
    columns = sim_context.find("encoder_bias")
    self._encoder_bias = None if columns is None else (columns, sim_context)
    self._bind_reward_terms(env)

  def _resolve_joint_ids(self, term_cfg, device: torch.device) -> torch.Tensor:
    asset_cfg = term_cfg.params.get("asset_cfg")
    ids = getattr(asset_cfg, "joint_ids", slice(None)) if asset_cfg is not None else slice(None)
    if isinstance(ids, slice):
      return torch.arange(self.num_joints, dtype=torch.long, device=device)[ids]
    return torch.as_tensor(ids, dtype=torch.long, device=device)

  def _bind_reward_terms(self, env: ManagerBasedRlEnv) -> None:
    rm = env.reward_manager
    active = set(rm.active_terms)
    dev = self._default_joint_pos.device
    if "action_rate_l2" in active:
      self.action_rate_weight = abs(float(rm.get_term_cfg("action_rate_l2").weight))
    if "joint_limit" in active:
      self.joint_limit_weight = abs(float(rm.get_term_cfg("joint_limit").weight))
    if "motion_ee_points" in active:
      tc = rm.get_term_cfg("motion_ee_points")
      tracked = list(env.command_manager.get_term("motion").cfg.body_names)
      self._ee_weight = abs(float(tc.weight))
      self._ee_std = float(tc.params["std"])
      self._ee_top_offset = float(tc.params["top_offset"])
      self._ee_ids = torch.tensor(
        [tracked.index(name) for name in tc.params["body_names"]], device=dev
      )
    if "waist_ref_pos" in active:
      tc = rm.get_term_cfg("waist_ref_pos")
      self._waist_ref_weight = abs(float(tc.weight))
      self._waist_ref_ids = self._resolve_joint_ids(tc, dev)
    if "waist_default_pos" in active:
      tc = rm.get_term_cfg("waist_default_pos")
      self._waist_default_weight = abs(float(tc.weight))
      self._waist_default_ids = self._resolve_joint_ids(tc, dev)
    if "standing_joint_vel" in active:
      tc = rm.get_term_cfg("standing_joint_vel")
      self._stand_vel_weight = abs(float(tc.weight))
      self._stand_vel_ids = self._resolve_joint_ids(tc, dev)
      self._stand_vel_scales = (
        float(tc.params.get("ref_speed_scale", 0.15)),
        float(tc.params.get("robot_speed_scale", 0.35)),
      )
    if "standing_pose_ref" in active:
      tc = rm.get_term_cfg("standing_pose_ref")
      self._stand_pos_weight = abs(float(tc.weight))
      self._stand_pos_ids = self._resolve_joint_ids(tc, dev)
      self._stand_pos_scales = (
        float(tc.params.get("ref_speed_scale", 0.15)),
        float(tc.params.get("robot_speed_scale", 0.35)),
      )
    if "action_acc_l2" in active:
      self._action_acc_weight = abs(float(rm.get_term_cfg("action_acc_l2").weight))
    if "dof_acc" in active:
      tc = rm.get_term_cfg("dof_acc")
      self._dof_acc_weight = abs(float(tc.weight))
      self._dof_acc_ids = self._resolve_joint_ids(tc, dev)
    if "torques" in active:
      tc = rm.get_term_cfg("torques")
      self._torque_weight = abs(float(tc.weight))
      self._bind_torque_model(env, self._resolve_joint_ids(tc, dev))
    if "fall_penalty" in active:
      self._fall_weight = abs(float(rm.get_term_cfg("fall_penalty").weight))

  def _bind_torque_model(self, env: ManagerBasedRlEnv, torque_ids: torch.Tensor) -> None:
    """BoosterMotorActuator parameters (env 0) of the joints the action drives."""
    term = env.action_manager.get_term(env.action_manager.active_terms[0])
    joint_ids = term.target_ids
    if set(torque_ids.tolist()) != set(joint_ids.tolist()):
      raise ValueError("the torques term must cover exactly the joints the action drives")
    names = ("stiffness", "damping", "saturation_effort", "velocity_limit_motor", "force_limit")
    params = torch.zeros(len(names), self.num_joints, device=joint_ids.device)
    for act in env.scene["robot"].actuators:
      for i, name in enumerate(names):
        params[i, act.target_ids] = getattr(act, name)[0]
    scale, offset = extract_action_scale_offset(env)
    self._torque_joint_ids = joint_ids
    self._torque_params = params[:, joint_ids]
    self._action_scale, self._action_offset = scale[0], offset[0]

  def _actuator_torque(
    self, action: torch.Tensor, joint_state: torch.Tensor
  ) -> torch.Tensor:
    """``BoosterMotorActuator.control_law`` on the predicted state, target from ``action``."""
    kp, kd, sat, v_max, f_max = self._torque_params
    qj, vj = joint_state.chunk(2, dim=-1)
    q, qd = qj[..., self._torque_joint_ids], vj[..., self._torque_joint_ids]
    target = action * self._action_scale + self._action_offset
    torque = kp * (target - q) - kd * qd
    limit = torch.minimum((sat * (1.0 - qd.abs() / v_max)).clamp(min=0.0), f_max)
    return torch.clamp(torque, -limit, limit)

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    flat = full_state.reshape(-1, self.full_state_dim)
    rep = compute_gencoord_state(flat)
    return rep.reshape(*full_state.shape[:-1], -1)

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    return full_state[..., :7]

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    j = self.num_joints
    c = self.substep_coeff
    _, _, v_b, w_b, qj, vj = decompose_rep_state(curr_rep_state)
    dv_b = prediction[..., 0:3]
    dw_b = prediction[..., 3:6]
    dvj = prediction[..., 6 : 6 + j]

    next_v_cur = v_b + dv_b
    next_w_cur = w_b + dw_b
    next_vj = vj + dvj
    next_qj = qj + (vj + c * dvj) * dt

    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, next_v_cur)
    w_global = quat_apply(root_quat, next_w_cur)
    v_pose = quat_apply(root_quat, v_b + c * dv_b)
    w_pose = quat_apply(root_quat, w_b + c * dw_b)
    next_root_pos = root_pos + v_pose * dt
    next_root_quat = quat_integrate(root_quat, w_pose, dt)

    next_v_b = quat_apply_inverse(next_root_quat, v_global)
    next_w_b = quat_apply_inverse(next_root_quat, w_global)
    world_down = torch.zeros_like(v_global)
    world_down[..., 2] = -1.0
    next_g_b = quat_apply_inverse(next_root_quat, world_down)

    next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
    next_rep = torch.cat(
      [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
      dim=-1,
    )
    return next_aux, next_rep

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    z, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos = torch.cat([aux_state[..., :2], z], dim=-1)
    root_quat = aux_state[..., 3:7]
    v_global = quat_apply(root_quat, v_b)
    w_global = quat_apply(root_quat, w_b)
    return torch.cat([root_pos, root_quat, qj, v_global, w_global, vj], dim=-1)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    _, _, _, _, joint_pos, joint_vel = decompose_rep_state(rep_state)
    return {
      **_root_loss_blocks(aux_state),
      "joint_pos": joint_pos,
      "joint_vel": joint_vel,
    }

  def world_frame_bodies(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    pos, quat, lin_vel, ang_vel = self.fk(
      root_pos,
      root_quat,
      qj,
      quat_apply(root_quat, v_b),
      quat_apply(root_quat, w_b),
      vj,
    )
    return pos, matrix_from_quat(quat), lin_vel, ang_vel

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    _, _, _, _, qj, vj = decompose_rep_state(rep_state)
    return torch.cat([qj, vj], dim=-1)

  def proprio_term_widths(self, num_actions: int) -> list[int]:
    return [3, 3, self.num_joints, self.num_joints, num_actions]

  def proprio_obs_dim(self, num_actions: int) -> int:
    return sum(self.proprio_term_widths(num_actions))

  def proprio_noise_bounds(
    self, num_actions: int, device: torch.device | str
  ) -> torch.Tensor:
    widths = self.proprio_term_widths(num_actions)
    halves = PROPRIO_NOISE_HALF_WIDTHS.values()
    return torch.cat(
      [torch.full((w,), h, device=device) for w, h in zip(widths, halves, strict=True)]
    )

  def add_proprio_noise(self, obs: torch.Tensor) -> torch.Tensor:
    return obs + ((torch.rand_like(obs) * 2 - 1) * self._proprio_noise_bounds).detach()

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    del aux_state
    _, g_b, _, w_b, _, _ = decompose_rep_state(rep_state)
    qj, vj = joint_state.chunk(2, dim=-1)
    qj_rel = qj - self._default_joint_pos
    if self._encoder_bias is not None:
      columns, sim_context = self._encoder_bias
      qj_rel = qj_rel + sim_context.denormalize(sim_ctx, columns)
    return torch.cat([g_b, w_b, qj_rel, vj], dim=-1)

  def compute_actor_sensor(
    self,
    rep_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    aux_state: torch.Tensor | None = None,
    joint_state: torch.Tensor | None = None,
    last_action: torch.Tensor | None = None,
    sim_actor_obs: torch.Tensor | None = None,
    noisy: bool = False,
  ) -> torch.Tensor:
    if self.actor_obs_mode == "rep_state":
      return rep_state
    if sim_actor_obs is not None:
      obs = sim_actor_obs
    else:
      if aux_state is None or joint_state is None or last_action is None:
        raise ValueError(
          "aux_state, joint_state and last_action are required to synthesize proprio obs"
        )
      obs = self.compute_wm_obs(rep_state, aux_state, joint_state, sim_ctx)
      obs = torch.cat([obs, last_action], dim=-1)
    if noisy:
      obs = self.add_proprio_noise(obs)
    return obs

  def compute_wm_goal(
    self,
    motion: MotionLoader,
    motion_times: torch.Tensor,
    aux_state: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    content = motion_goal_window(motion, motion_times)
    target_pos, target_quat = motion_anchor_window(motion, motion_times)
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    return self._assemble_goal(content, root_pos, root_quat, target_pos, target_quat)

  def _standing_gate(
    self,
    next_aux_state: torch.Tensor,
    next_rep_state: torch.Tensor,
    target_body_lin_vel_w: torch.Tensor,
    target_body_ang_vel_w: torch.Tensor,
    target_joint_vel: torch.Tensor,
    joint_ids: torch.Tensor,
    ref_speed_scale: float,
    robot_speed_scale: float,
  ) -> torch.Tensor:
    _, _, v_b, _, _, _ = decompose_rep_state(next_rep_state)
    v_ref = torch.linalg.norm(target_body_lin_vel_w[..., 0, :], dim=-1)
    w_ref = torch.linalg.norm(target_body_ang_vel_w[..., 0, :], dim=-1)
    jv_ref_rms = torch.sqrt(
      torch.mean(target_joint_vel[..., joint_ids].square(), dim=-1) + 1e-12
    )
    ref_activity = v_ref + 0.5 * w_ref + 0.25 * jv_ref_rms
    ref_still = torch.exp(-ref_activity / ref_speed_scale)
    root_lin_vel_w = quat_apply(next_aux_state[..., 3:7], v_b)
    robot_xy_speed = torch.sqrt(
      root_lin_vel_w[..., :2].square().sum(dim=-1) + 1e-12
    )
    not_pushed = torch.exp(-robot_xy_speed / robot_speed_scale)
    # Detach gate so BPTT does not incentivize horizontal drift to suppress standing penalties.
    return (ref_still * not_pushed).detach()

  def compute_wm_reward_from_reference(
    self,
    next_rep_state: torch.Tensor,
    next_aux_state: torch.Tensor,
    next_joint_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    target_body_pos_w: torch.Tensor,
    target_body_quat_w: torch.Tensor,
    target_body_lin_vel_w: torch.Tensor,
    target_body_ang_vel_w: torch.Tensor,
    target_joint_pos: torch.Tensor | None = None,
    target_joint_vel: torch.Tensor | None = None,
    *,
    prev_joint_state: torch.Tensor,
    prev_last_action: torch.Tensor,
    term_prob: torch.Tensor,
  ) -> torch.Tensor:
    rew = tracking_reward(
      next_aux_state,
      *self.world_frame_bodies(next_aux_state, next_rep_state),
      next_joint_state,
      action,
      last_action,
      target_body_pos_w,
      target_body_quat_w,
      target_body_lin_vel_w,
      target_body_ang_vel_w,
      self._soft_joint_pos_limits,
      self.dt,
      action_rate_weight=self.action_rate_weight,
      joint_limit_weight=self.joint_limit_weight,
      ee_ids=self._ee_ids,
      ee_top_offset=self._ee_top_offset,
      ee_weight=self._ee_weight,
      ee_std=self._ee_std,
    )
    penalty = torch.zeros_like(rew)
    qj, vj = next_joint_state.chunk(2, dim=-1)
    if self._waist_ref_weight > 0.0 and target_joint_pos is not None:
      diff = qj[..., self._waist_ref_ids] - target_joint_pos[..., self._waist_ref_ids]
      penalty = penalty + self._waist_ref_weight * diff.square().sum(dim=-1)
    if self._waist_default_weight > 0.0:
      diff = qj[..., self._waist_default_ids] - self._default_joint_pos[self._waist_default_ids]
      penalty = penalty + self._waist_default_weight * diff.square().sum(dim=-1)
    if self._stand_vel_weight > 0.0 and target_joint_vel is not None:
      gate = self._standing_gate(
        next_aux_state,
        next_rep_state,
        target_body_lin_vel_w,
        target_body_ang_vel_w,
        target_joint_vel,
        self._stand_vel_ids,
        *self._stand_vel_scales,
      )
      penalty = penalty + self._stand_vel_weight * vj[..., self._stand_vel_ids].square().sum(dim=-1) * gate
    if self._stand_pos_weight > 0.0 and target_joint_pos is not None and target_joint_vel is not None:
      gate = self._standing_gate(
        next_aux_state,
        next_rep_state,
        target_body_lin_vel_w,
        target_body_ang_vel_w,
        target_joint_vel,
        self._stand_pos_ids,
        *self._stand_pos_scales,
      )
      diff = qj[..., self._stand_pos_ids] - target_joint_pos[..., self._stand_pos_ids]
      penalty = penalty + self._stand_pos_weight * diff.square().sum(dim=-1) * gate
    if self._action_acc_weight > 0.0:
      acc = action - 2 * last_action + prev_last_action
      penalty = penalty + self._action_acc_weight * acc.square().sum(dim=-1)
    if self._dof_acc_weight > 0.0:
      _, prev_vj = prev_joint_state.chunk(2, dim=-1)
      ids = self._dof_acc_ids
      qdd = (vj[..., ids] - prev_vj[..., ids]) / self.dt
      penalty = penalty + self._dof_acc_weight * qdd.square().sum(dim=-1)
    if self._torque_weight > 0.0:
      torque = self._actuator_torque(action, next_joint_state)
      penalty = penalty + self._torque_weight * torque.square().sum(dim=-1)
    # Expected fall penalty: the imagined rollout already weights it by survival.
    penalty = penalty + self._fall_weight * term_prob
    return rew - self.dt * penalty


def create_representation(
  full_state_dim: int,
  num_actions: int,
  dt: float,
  decimation: int,
  default_joint_pos: torch.Tensor,
  actor_obs_mode: Literal["rep_state", "proprio"] = "rep_state",
) -> GenCoordRepresentation:
  """Create a generalized-coordinate representation sized to the environment."""
  num_joints = infer_num_joints_from_state_dim(full_state_dim)
  return GenCoordRepresentation(
    num_joints,
    default_joint_pos,
    num_actions=num_actions,
    dt=dt,
    decimation=decimation,
    actor_obs_mode=actor_obs_mode,
  )
