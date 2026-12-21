# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""World model dynamics, multi-encoder actor, and task-goal specifications."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import quat_apply_inverse
from tensordict import TensorDict

from colosseum.algorithm.supermimic.representations import actor_goal_dim
from colosseum.algorithm.normalization import EmpiricalNormalization

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from colosseum.algorithm.supermimic.representations import GenCoordRepresentation


def build_mlp(
  input_dim: int,
  hidden_dims: tuple[int, ...],
  output_dim: int,
) -> nn.Sequential:
  """MLP: ``input_dim -> (Linear -> LN -> GELU)* -> Linear(output_dim)``."""
  layers: list[nn.Module] = []
  curr = input_dim
  for h in hidden_dims:
    layers += [nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()]
    curr = h
  layers.append(nn.Linear(curr, output_dim))
  return nn.Sequential(*layers)


class Dynamics(nn.Module):
  """Differentiable forward model:
  ``(rep_state, action, aux_state, sim_ctx, prev_action) -> (next_aux, next_rep)``."""

  def __init__(
    self,
    representation: GenCoordRepresentation,
    num_actions: int,
    sim_ctx_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...],
    use_prev_action: bool = False,
  ):
    super().__init__()
    self.use_prev_action = use_prev_action
    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.dt = representation.dt
    self._apply_prediction = representation.apply_prediction

    self.register_buffer("action_scale", action_scale.clone())
    self.register_buffer("action_offset", action_offset.clone())

    self.state_normalizer = EmpiricalNormalization(self.num_rep_state)
    self.action_normalizer = EmpiricalNormalization(num_actions)

    self.mlp = build_mlp(
      self.num_rep_state + num_actions * (1 + use_prev_action) + sim_ctx_dim,
      hidden_dims,
      output_dim=representation.prediction_dim,
    )

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    return action * self.action_scale + self.action_offset

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    prev_action: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = [
      self.state_normalizer(rep_state),
      self.action_normalizer(self.proc(action)),
    ]
    if self.use_prev_action:
      inputs.append(self.action_normalizer(self.proc(prev_action)))
    x = torch.cat([*inputs, sim_ctx], dim=-1)
    with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
      prediction = self.mlp(x).float()
    return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

  def normalizers(self) -> list[EmpiricalNormalization]:
    return [self.state_normalizer, self.action_normalizer]


# ---------------------------------------------------------------------------
# Task specs & multi-encoder actor
# ---------------------------------------------------------------------------

ExtractFromMotion = Callable[["MotionLoader", torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class TaskSpec:
  name: str
  goal_dim: int
  extract_training_goal: ExtractFromMotion


@dataclass(frozen=True)
class VelocityTaskCfg:
  lin_vel_x_range: tuple[float, float] = (-1.5, 1.5)
  lin_vel_y_range: tuple[float, float] = (-0.5, 0.5)
  ang_vel_z_range: tuple[float, float] = (-3.14, 3.14)
  window_frames: int = 25
  command_noise: tuple[float, float, float] = (0.5, 0.5, 0.785)


@dataclass(frozen=True)
class TasksCfg:
  velocity: VelocityTaskCfg = field(default_factory=VelocityTaskCfg)


def build_actor_obs_td(
  goals_by_name: dict[str, torch.Tensor],
  history: torch.Tensor,
  critic: torch.Tensor | None = None,
) -> TensorDict:
  obs: dict[str, torch.Tensor] = {"history": history}
  if critic is not None:
    obs["critic"] = critic
  obs.update({f"goal_{name}": goal for name, goal in goals_by_name.items()})
  return TensorDict(obs, batch_size=[history.shape[0]], device=history.device)


def make_motion_task(
  representation: GenCoordRepresentation, num_goals: int
) -> TaskSpec:
  def extract(motion, motion_times, aux_state):
    _, actor_goal = representation.compute_wm_goal(motion, motion_times, aux_state)
    return actor_goal

  return TaskSpec(
    name="motion",
    goal_dim=actor_goal_dim(num_goals),
    extract_training_goal=extract,
  )


def make_velocity_task(
  cfg: VelocityTaskCfg,
  device: str = "cpu",
) -> TaskSpec:
  lo = torch.tensor(
    [cfg.lin_vel_x_range[0], cfg.lin_vel_y_range[0], cfg.ang_vel_z_range[0]],
    device=device,
  )
  hi = torch.tensor(
    [cfg.lin_vel_x_range[1], cfg.lin_vel_y_range[1], cfg.ang_vel_z_range[1]],
    device=device,
  )
  noise_half = torch.tensor(cfg.command_noise, device=device)

  def _centered_mean(track, motion_times):
    if cfg.window_frames <= 1:
      return track[motion_times]
    half = cfg.window_frames // 2
    offsets = (
      torch.arange(cfg.window_frames, device=motion_times.device, dtype=motion_times.dtype)
      - half
    )
    idx = (motion_times.unsqueeze(-1) + offsets).clamp(min=0, max=track.shape[0] - 1)
    return track[idx].mean(dim=1)

  def extract(motion, motion_times, aux_state):
    quat = aux_state[:, 3:7]
    v_b = quat_apply_inverse(quat, _centered_mean(motion.root_lin_vel_w, motion_times))
    w_b = quat_apply_inverse(quat, _centered_mean(motion.root_ang_vel_w, motion_times))
    cmd = torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1)
    noise = (torch.rand_like(cmd) * 2 - 1) * noise_half.to(cmd.device)
    return torch.clamp(cmd + noise, lo.to(cmd.device), hi.to(cmd.device))

  return TaskSpec(name="velocity", goal_dim=3, extract_training_goal=extract)


def resolve_task_specs(
  tasks: TasksCfg,
  representation: GenCoordRepresentation,
  num_goals: int,
  device: str = "cpu",
) -> list[TaskSpec]:
  return [
    make_motion_task(representation, num_goals),
    make_velocity_task(tasks.velocity, device),
  ]


class MultiEncoderAE(nn.Module):
  """Per-task goal encoders + shared decoder with tanh-bounded latent."""

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    task_specs: list[TaskSpec],
    slot_mix: dict[str, float],
    latent_dim: int,
    hidden_dims: tuple[int, ...],
    latent_bc_weight: float,
    history_length: int,
    encoder_hidden_dims: tuple[int, ...] | None = None,
    latent_bound: str = "tanh",
    recon_weight: float = 0.0,
    history_frames: tuple[int, ...] | None = None,
  ):
    super().__init__()
    if not task_specs:
      raise ValueError("task_specs must be non-empty")
    self.obs_dim = obs_dim
    self.history_length = history_length
    self.latent_dim = latent_dim
    self.latent_bc_weight = latent_bc_weight
    self.task_specs = task_specs
    self._task_names = [ts.name for ts in task_specs]
    self._anchor = self._task_names[0]
    self._aux_loss = torch.zeros(0)
    self._recon_loss = torch.zeros(0)
    self.scaled_bound = latent_bound == "scaled_tanh"
    self.recon_weight = recon_weight
    frames = range(history_length) if history_frames is None else history_frames
    if max(frames) >= history_length:
      raise ValueError(f"history_frames {history_frames} exceed history_length {history_length}")
    # Oldest first, as in the history buffer (t is its last row).
    self.register_buffer(
      "_frames", torch.tensor(sorted(history_length - 1 - k for k in frames)), persistent=False
    )

    self.obs_normalizer = EmpiricalNormalization(obs_dim)
    self.goal_normalizers = nn.ModuleDict(
      {ts.name: EmpiricalNormalization(ts.goal_dim) for ts in task_specs}
    )
    self.encoders = nn.ModuleDict(
      {
        ts.name: build_mlp(ts.goal_dim, encoder_hidden_dims or hidden_dims, output_dim=latent_dim)
        for ts in task_specs
      }
    )
    self.decoder = build_mlp(
      latent_dim + len(self._frames) * obs_dim,
      hidden_dims,
      output_dim=action_dim,
    )
    self.recon = (
      build_mlp(latent_dim, encoder_hidden_dims or hidden_dims, task_specs[0].goal_dim)
      if recon_weight > 0.0
      else None
    )
    self.set_slot_mix(slot_mix)
    for name in ("ref_ids", "ref_q0", "ref_scale"):  # set by set_reference_action
      self.register_buffer(name, None)

  def set_reference_action(
    self, ids: torch.Tensor, q0: torch.Tensor, scale: torch.Tensor
  ) -> None:
    """Add (q_ref[ids] - q0) / scale to the motion action, q_ref the goal's first-frame
    joint positions (the reference the action is judged against)."""
    self.ref_ids, self.ref_q0, self.ref_scale = ids.long(), q0.float(), scale.float()
    last = self.decoder[-1]
    with torch.no_grad():
      last.weight.mul_(0.01)
      last.bias.zero_()

  def _ref_action(self, motion_goal: torch.Tensor) -> torch.Tensor | float:
    if self.ref_ids is None:
      return 0.0
    return (motion_goal[:, self.ref_ids] - self.ref_q0) / self.ref_scale

  def _bound(self, h: torch.Tensor) -> torch.Tensor:
    if not self.scaled_bound:
      return torch.tanh(h)
    # Holosoma: (tanh(h + s) l - o) / w, s = artanh(o / l): z(0) = 0, range (-1.00, 0.94).
    return (torch.tanh(h + 0.032237) * 15.5155 - 0.5) / 16.0

  def _gather(self, history_n: torch.Tensor) -> torch.Tensor:
    return history_n[:, self._frames].flatten(start_dim=1)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    unknown = set(slot_mix) - set(self._task_names)
    if unknown:
      raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
    fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
    if any(frac < 0.0 for frac in fractions):
      raise ValueError(f"slot_mix fractions must be non-negative; got {slot_mix}")
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
      raise ValueError(f"slot_mix must sum to 1.0; got {total}")
    self._slot_fractions = fractions

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    off = 0
    last = len(self._slot_fractions) - 1
    for i, frac in enumerate(self._slot_fractions):
      hi = batch_size if i == last else off + int(round(batch_size * frac))
      ranges.append((off, hi))
      off = hi
    return ranges

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    slots = self.slot_ranges(obs_td.shape[0])
    enc_outs: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      goal_n = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])
      enc_outs.append(self.encoders[name](goal_n))

    self._aux_loss = self._compute_aux_loss(obs_td, slots)

    z = torch.cat([self._bound(eo) for eo in enc_outs], dim=0)
    if self.recon is not None and self.training:
      lo, hi = slots[0]
      goal_n = self.goal_normalizers[self._anchor](obs_td[f"goal_{self._anchor}"][lo:hi])
      err = ((self.recon(z[lo:hi]) - goal_n.detach()) ** 2).mean(dim=-1)
      self._recon_loss = err.detach().mean()
      self._aux_loss = self._aux_loss.clone()
      self._aux_loss[lo:hi] += self.recon_weight * err
    history_n = self.obs_normalizer(obs_td["history"])
    out = self.decoder(torch.cat([z, self._gather(history_n)], dim=-1))
    if self.ref_ids is None:
      return out
    lo, hi = slots[0]  # the anchor (motion) task's rows
    ref = self._ref_action(obs_td[f"goal_{self._anchor}"][lo:hi])
    return torch.cat([out[:lo], out[lo:hi] + ref, out[hi:]])

  def act_motion(self, history: torch.Tensor, motion_goal: torch.Tensor) -> torch.Tensor:
    """Deterministic inference for the anchor ``motion`` task (used by rollouts)."""
    goal_n = self.goal_normalizers[self._anchor](motion_goal)
    z = self._bound(self.encoders[self._anchor](goal_n))
    history_n = self.obs_normalizer(history)
    out = self.decoder(torch.cat([z, self._gather(history_n)], dim=-1))
    return out + self._ref_action(motion_goal)

  def _compute_aux_loss(
    self, obs_td: TensorDict, slots: list[tuple[int, int]]
  ) -> torch.Tensor:
    out = torch.zeros(obs_td.shape[0], device=obs_td.device)
    if not self.training or self.latent_bc_weight == 0.0:
      return out
    anchor = self._anchor
    anchor_goal_d = self.goal_normalizers[anchor](obs_td[f"goal_{anchor}"]).detach()
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if name == anchor or lo == hi:
        continue
      goal_n_d = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi]).detach()
      z = self._bound(self.encoders[name](goal_n_d))
      with torch.no_grad():
        z_anchor = self._bound(self.encoders[anchor](anchor_goal_d[lo:hi]))
      out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
    return out

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    stats = {"bc_loss": self._aux_loss.mean().detach()}
    if self._recon_loss.numel():
      stats["recon_loss"] = self._recon_loss
    return stats

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    obs = obs_td["history"][:, -1]
    self.obs_normalizer.update(obs)
    for name, (lo, hi) in zip(
      self._task_names, self.slot_ranges(obs.shape[0]), strict=True
    ):
      if lo == hi:
        continue
      self.goal_normalizers[name].update(obs_td[f"goal_{name}"][lo:hi])
