# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""Differentiable world model environment for BPTT policy optimization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from colosseum.algorithm.supermimic.models import TaskSpec, build_actor_obs_td
from colosseum.mdp.metrics import reference_foot_contact

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from colosseum.algorithm.supermimic.models import Dynamics
  from colosseum.algorithm.supermimic.replay_buffer import ReplayBuffer
  from colosseum.algorithm.supermimic.representations import GenCoordRepresentation


class WorldModelEnv:
  """Differentiable world model environment for motion tracking."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: GenCoordRepresentation,
    env: ManagerBasedRlEnv,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
  ) -> None:
    assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
    self.dynamics = dynamics
    self.representation = representation
    self.task_specs = task_specs
    self.history_length = history_length

    unwrapped = getattr(env, "unwrapped", env)
    self.max_step_reward = unwrapped.step_dt * sum(
      term.weight for term in unwrapped.cfg.rewards.values() if term.weight > 0.0
    )

    motion_cmd = unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    self._body_names = list(motion_cmd.cfg.body_names)
    self._contact_weight = 0.0
    self._anchor_index = motion_cmd.motion_anchor_body_index

    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    terms = unwrapped.cfg.terminations
    self._termination_softness = termination_softness
    # Evaluation envs terminate on falls only; imagination never runs there.
    if "anchor_pos" in terms:
      self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
      self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]

  def set_contact_reward(self, weight: float) -> None:
    """InstantTrack's contact reward, imagination only. A foot is down when its ankle-roll
    link is below its clip's floor (5th-percentile height) + 1.5 cm; the reference also
    needs horizontal speed below 0.5 m/s (InstantTrack's ``set_ref_contact``)."""
    self._feet = [i for i, n in enumerate(self._body_names) if n.endswith("ankle_roll_link")]
    assert len(self._feet) == 2, f"two ankle-roll links among {self._body_names}"
    self._contact_height, self._ref_contact = reference_foot_contact(self.motion, self._feet)
    self._contact_weight = weight
    self.max_step_reward += 2 * weight * self.representation.dt

  def _contact_reward(self) -> torch.Tensor:
    pos, _, vel, _ = self.representation.world_frame_bodies(self.aux_state, self.rep_state)
    height = self._contact_height[self.motion_times]
    c_sim = torch.sigmoid((height - pos[..., self._feet, 2]) / 0.005)
    c_ref = self._ref_contact[self.motion_times]
    slip = vel[..., self._feet, :2].square().sum(-1)
    r = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
    return self._contact_weight * r.mean(-1) * self.representation.dt

  def reset(self, batch: TensorDict) -> TensorDict:
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    self.last_actions = batch["prev_action"].detach()
    self.prev_last_actions = batch["prev_prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    prev_joint_state = self.joint_state
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx, self.last_actions
    )
    self.joint_state = self.representation.joint_state(self.rep_state)
    term_prob = self._compute_term_prob(self.aux_state, *self._ref_body_state[:2])
    rewards = self.representation.compute_wm_reward_from_reference(
      self.rep_state,
      self.aux_state,
      self.joint_state,
      actions,
      self.last_actions,
      *self._ref_body_state,
      target_joint_pos=self._ref_joint_pos,
      target_joint_vel=self._ref_joint_vel,
      prev_joint_state=prev_joint_state,
      prev_last_action=self.prev_last_actions,
      term_prob=term_prob,
    )
    if self._contact_weight > 0:
      rewards = rewards + self._contact_reward()
    self.prev_last_actions = self.last_actions
    self.last_actions = actions

    self._compute_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()
    return self.get_observations(), rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self._wm_goal_obs, self.sim_ctx], dim=-1)
    return build_actor_obs_td(self._task_goal_obs, history, critic)

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
    anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
    ref_gravity_z = 2 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
    root_gravity_z = 2 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
    tilt_error = (ref_gravity_z - root_gravity_z).abs()
    normalized_error = torch.maximum(
      height_error / self._anchor_pos_threshold,
      tilt_error / self._anchor_ori_threshold,
    )
    return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

  def _compute_commands(self) -> None:
    next_motion_times = self.motion_times + 1
    ends = self.motion.motion_ends
    pos = torch.searchsorted(ends, next_motion_times).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == next_motion_times
    self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
    self._update_goal()

  def _update_goal(self) -> None:
    self._ref_body_state = self.motion.body_state(self.motion_times)
    self._ref_joint_pos = self.motion.joint_pos[self.motion_times]
    self._ref_joint_vel = self.motion.joint_vel[self.motion_times]
    self._wm_goal_obs, actor_goal = self.representation.compute_wm_goal(
      self.motion, self.motion_times, self.aux_state
    )
    self._task_goal_obs = {"motion": actor_goal}
    for ts in self.task_specs[1:]:
      self._task_goal_obs[ts.name] = ts.extract_training_goal(
        self.motion, self.motion_times, self.aux_state
      )

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def sample_start(
  buffer: ReplayBuffer, history_length: int, batch_size: int
) -> TensorDict:
  """Sample start states for :meth:`WorldModelEnv.reset`."""
  if history_length == 1:
    return buffer.sample(1, batch_size).squeeze(1)
  window, padded = buffer.sample_causal(history_length, batch_size)
  return window[:, -1].set("sensor_window", window["actor_obs"]).set("pad_mask", padded)
