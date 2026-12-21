# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""SuperMimic algorithm implementing Colosseum's BaseAlgorithm (train.py & play.py)."""

from __future__ import annotations

import copy
import importlib
import statistics
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

from colosseum.algorithm.base_algorithm import BaseAlgorithm
from colosseum.algorithm.supermimic.learners import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
  WorldModelLearner,
  WorldModelLearnerCfg,
)
from colosseum.algorithm.supermimic.models import (
  Dynamics,
  MultiEncoderAE,
  TasksCfg,
  build_actor_obs_td,
  build_mlp,
  resolve_task_specs,
)
from colosseum.algorithm.supermimic.replay_buffer import FieldSpec, ReplayBuffer
from colosseum.algorithm.supermimic.representations import (
  GenCoordRepresentation,
  create_representation,
)
from colosseum.algorithm.supermimic.reset_sampling import ReturnSampler, ReturnSamplerCfg
from colosseum.algorithm.supermimic.sim_context import SimContext
from colosseum.algorithm.supermimic.utils import (
  extract_action_scale_offset,
  mirror_full_state,
  unpack_obs_dims,
)
from colosseum.algorithm.supermimic.world_model_env import WorldModelEnv, sample_start
from colosseum.config.types.algorithm import SuperMimicConfig, register_algorithm
from colosseum.utils.logger import extract_episode_metrics


def _resolve(target: str) -> Callable:
  """A ``module:function`` string's function."""
  module, name = target.split(":")
  return getattr(importlib.import_module(module), name)


@dataclass
class WorldModel:
  representation: GenCoordRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  num_goals: int
  num_actions: int

  def bundle(self) -> dict:
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(
  cfg: SuperMimicConfig, env: ManagerBasedRlEnv, device: str
) -> WorldModel:
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError("history_length > 1 requires actor_obs='proprio'")

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.action_manager.total_action_dim

  sim_context = SimContext.from_env(env)
  sim_ctx_dim = sim_context.output_dim

  default_joint_pos = env.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    num_full_state,
    num_actions,
    env.step_dt,
    env.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)
  representation.bind(env, sim_context)

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
    use_prev_action=cfg.dynamics_prev_action,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=num_goals,
    num_actions=num_actions,
  )


def build_actor(
  cfg: SuperMimicConfig,
  wm: WorldModel,
  device: str,
  tasks: TasksCfg | None = None,
) -> MultiEncoderAE:
  rep = wm.representation
  obs_dim = (
    rep.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else rep.proprio_obs_dim(wm.num_actions)
  )
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=resolve_task_specs(tasks or TasksCfg(), rep, wm.num_goals, device),
    slot_mix=cfg.slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    history_length=cfg.history_length,
    encoder_hidden_dims=cfg.encoder_hidden_dims,
    latent_bound=cfg.latent_bound,
    recon_weight=cfg.recon_weight,
    history_frames=cfg.history_frames,
  ).to(device)


class _Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


@register_algorithm("supermimic", config_class=SuperMimicConfig)
class SuperMimic(BaseAlgorithm):
  """SuperMimic differentiable world-model + BPTT motion tracker."""

  def __init__(
    self,
    config: SuperMimicConfig,
    env: ManagerBasedRlEnv,
    device: str | torch.device,
    log_fn: Callable[[dict[str, float], int], None],
    log_interval: int,
  ) -> None:
    super().__init__(config, env, device, log_fn, log_interval)
    self.config: SuperMimicConfig = config
    dev_str = str(self.device)

    wm = build_world_model(config, env, dev_str)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    self.action_manager = env.action_manager
    self.motion_cmd = env.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion

    logger.info(
      f"SuperMimic: state={self._representation.full_state_dim}, "
      f"rep={self._representation.rep_state_dim}, actions={self._num_actions}, "
      f"goals={self._num_goals}, sim_ctx={self._sim_context.output_dim} "
      f"({[s.name for s in self._sim_context.specs]}), "
      f"clips={len(self.motion.motion_names)}, frames={self.motion.time_step_total}"
    )

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=config.buffer_size,
      num_envs=env.num_envs,
      device=dev_str,
    )
    self._wm_cfg = WorldModelLearnerCfg(
      lr=config.wm_lr,
      muon_weight_decay=config.muon_weight_decay,
      num_batches=config.wm_num_batches,
      batch_size=min(config.wm_batch_size, env.num_envs * config.buffer_size),
      horizon=config.wm_horizon,
    )
    self._policy_cfg = ActorCriticPolicyLearnerCfg(
      lr=config.policy_lr,
      muon_weight_decay=config.muon_weight_decay,
      num_batches=config.policy_num_batches,
      batch_size=min(config.policy_batch_size, env.num_envs * config.buffer_size),
      horizon=config.policy_horizon,
      gamma=config.gamma,
      lam=config.lam,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics,
      self._representation,
      self._wm_cfg,
      device=dev_str,
      use_cuda_graphs=config.use_cuda_graphs,
      mirror=self._world_model_mirror() if config.wm_mirror > 0 else None,
      mirror_share=config.wm_mirror,
    )
    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None
    self._init_policy(dev_str)

    self.actor = self.policy_learner.actor
    self.ema_actor = (
      copy.deepcopy(self.actor).requires_grad_(False) if config.policy_ema > 0 else None
    )
    # SuperMimic owns its normalizers inside MultiEncoderAE; satisfy play.py's contract.
    self.actor_obs_normalizer = nn.Identity()  # type: ignore[assignment]
    self.critic_obs_normalizer = nn.Identity()  # type: ignore[assignment]
    self.estimator = nn.Identity()
    self._eval_hist: torch.Tensor | None = None
    self._last_obs_dict: dict[str, torch.Tensor] | None = None

  def _init_policy(self, dev_str: str) -> None:
    actor = build_actor(self.config, self._wm, dev_str)
    if self.config.policy_ref_action:
      term = self.env.action_manager.get_term(self.env.action_manager.active_terms[0])
      actor.set_reference_action(term._target_ids, term.offset[0], term.scale[0])
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.config.slot_mix.get(ts.name, 0.0) > 0.0
    ]
    self.wm_env = WorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      task_specs=self._active_task_specs,
      history_length=self.config.history_length,
      termination_softness=self.config.termination_softness,
    )
    if self.config.contact_reward > 0:
      self.wm_env.set_contact_reward(self.config.contact_reward)
    self._configure_reset_sampling(dev_str)

    if self.config.use_critic:
      critic_dim = (
        self._representation.rep_state_dim
        + self._num_goals
        + self._sim_context.output_dim
      )
      critic = build_mlp(critic_dim, self.config.critic_hidden_dims, output_dim=1).to(
        dev_str
      )
      self.policy_learner: BpttPolicyLearner = ActorCriticPolicyLearner(
        actor,
        critic,
        self.wm_env,
        self._policy_cfg,
        device=dev_str,
        use_cuda_graphs=self.config.use_cuda_graphs,
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor,
        self.wm_env,
        BpttPolicyLearnerCfg(
          lr=self._policy_cfg.lr,
          muon_weight_decay=self._policy_cfg.muon_weight_decay,
          num_batches=self._policy_cfg.num_batches,
          batch_size=self._policy_cfg.batch_size,
          horizon=self._policy_cfg.horizon,
          gamma=self._policy_cfg.gamma,
          survival_masking=self._policy_cfg.survival_masking,
          beta2=self._policy_cfg.beta2,
          grad_clip_value=self._policy_cfg.grad_clip_value,
        ),
        device=dev_str,
        use_cuda_graphs=self.config.use_cuda_graphs,
      )

  def _configure_reset_sampling(self, dev_str: str) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    mode = self.config.sampling_mode
    # play_env_cfg uses sampling_mode="start" (no ReturnSampler needed in play mode).
    if mode == "return" and env_mode != "external":
      mode = env_mode
    expected = "external" if mode == "return" else mode
    if env_mode != expected:
      raise RuntimeError(
        f"sampling_mode='{mode}' requires motion command in "
        f"'{expected}' mode, got '{env_mode}'"
      )
    if mode != "return":
      return
    bins, frames = self.motion_cmd.bin_count, self.motion.time_step_total
    # The bin 1 s before each bin, within its clip (InstantTrack's failure resets).
    start = torch.arange(bins, device=dev_str) * frames // bins
    clip = torch.searchsorted(self.motion.motion_ends, start, right=True)
    clip_start = torch.cat([self.motion.motion_ends.new_zeros(1), self.motion.motion_ends])[clip]
    prev_frame = torch.maximum(start - round(1.0 / self.env.step_dt), clip_start)
    self._sampler = ReturnSampler(
      cfg=ReturnSamplerCfg(fail_share=self.config.fail_reset),
      bin_count=bins,
      frame_count=frames,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      device=dev_str,
      bin_prev=(prev_frame * bins // frames).clamp(max=bins - 1),
    )

  @property
  def _stores_actor_obs(self) -> bool:
    return (
      self._representation.actor_obs_mode == "proprio"
      and self.config.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "prev_prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
      "sim_ctx": FieldSpec(self._sim_context.output_dim),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    return schema

  def _seed_sim_history(self, obs: dict[str, torch.Tensor]) -> None:
    if self.config.history_length == 1:
      return
    seed = self._representation.add_proprio_noise(obs["actor"].to(self.device))
    self._sim_history = seed.unsqueeze(1).repeat(1, self.config.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    if self.config.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    if self.config.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.config.actor_obs == "proprio"
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio,
    )
    goals = {
      ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state)
      for ts in self._active_task_specs
    }
    return build_actor_obs_td(goals, self._collection_history(sensor))

  def _flush_normalization(self) -> None:
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self.actor.train()
    for actor_td in actor_inputs:
      self.actor.update_normalization(actor_td)
    self._pending_norm_updates.clear()

  def _step_env(
    self, obs: dict[str, torch.Tensor]
  ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    with torch.inference_mode():
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )

      self.actor.eval()
      actions = self.actor(actor_td)
      if self.config.action_noise_std > 0.0:
        noise = torch.randn_like(actions) * self.config.action_noise_std
        noise_free = round(self.config.noise_free_share * self.env.num_envs)
        if noise_free:
          noise[-noise_free:] = 0.0
        actions = actions + noise

      prev_action = self.action_manager.action.clone()
      prev_prev_action = self.action_manager.prev_action.clone()
      next_obs, rewards, terminated_t, truncated_t, infos = self.env.step(actions)
      terminated = terminated_t.to(self.device, torch.bool)
      truncated = truncated_t.to(self.device, torch.bool)
      dones = terminated | truncated
      self.update_episode_counts(terminated, truncated)
      if "log" in infos and dones.any():
        self.latest_episode_metrics = extract_episode_metrics(infos["log"])

      fields: dict[str, torch.Tensor] = {
        "state": curr_states,
        "action": actions.detach().clone(),
        "prev_action": prev_action,
        "prev_prev_action": prev_prev_action,
        "motion_time": motion_times,
        "terminated": terminated,
        "truncated": truncated,
        "sim_ctx": sim_ctx,
      }
      if self._stores_actor_obs:
        fields["actor_obs"] = sim_actor_obs
      self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))
      self._pending_norm_updates.append(
        (curr_states.clone(), actions.detach().clone(), actor_td.detach().clone())
      )

      self._advance_sim_history(next_obs["actor"].to(self.device), dones)

      if self._sampler is not None:
        manager = self.env.termination_manager
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        weights = self._sampler.record(
          motion_times,
          rewards.to(self.device),
          terminated & ~truncated,
          clip_end,
          truncated & ~clip_end,
        )
        if weights is not None:
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return next_obs, rewards, dones

  def _world_model_mirror(self) -> Callable[[TensorDict], TensorDict]:
    """Left-right reflection of a world-model batch (InstantTrack's ``--wm_mirror``)."""
    cfg = self.config
    assert cfg.mirror_joints_fn and cfg.mirror_actions_fn, "wm_mirror needs the mirror functions"
    joints, actions = (_resolve(f) for f in (cfg.mirror_joints_fn, cfg.mirror_actions_fn))
    ctx = self._sim_context

    def mirror(td: TensorDict) -> TensorDict:
      return td.set("state", mirror_full_state(td["state"], joints)) \
        .set("action", actions(td["action"])) \
        .set("prev_action", actions(td["prev_action"])) \
        .set("sim_ctx", ctx.mirror(td["sim_ctx"], joints))  # fmt: skip

    return mirror

  @property
  def deploy_actor(self) -> nn.Module:
    """The actor checkpoints, evaluation and export use: the average if there is one."""
    return self.ema_actor if self.ema_actor is not None else self.actor

  @torch.no_grad()
  def _update_ema(self) -> None:
    live = list(self.actor.parameters()) + list(self.actor.buffers())
    avg = list(self.ema_actor.parameters()) + list(self.ema_actor.buffers())
    for a, b in zip(avg, live):
      if a.is_floating_point():
        a.lerp_(b, 1 - self.config.policy_ema)
      else:
        a.copy_(b)

  def get_actor_obs(self, obs: Any) -> torch.Tensor:
    assert isinstance(obs, dict), "SuperMimic requires dict observations"
    self._last_obs_dict = obs
    return obs["full_state"]

  def _eval_get_action(self, obs: torch.Tensor) -> torch.Tensor:
    """Deterministic motion-tracking inference for ``play.py`` and rollout recording."""
    rep = self._representation
    full_state = obs.to(self.device)
    rep_state = rep.represent(full_state)
    aux_state = rep.extract_aux_state(full_state)
    if rep.actor_obs_mode == "rep_state":
      sensor = rep_state
    else:
      assert self._last_obs_dict is not None
      sensor = self._last_obs_dict["actor"].to(self.device)

    hist_len = self.deploy_actor.history_length
    reset = self.env.episode_length_buf == 0
    if self._eval_hist is None or self._eval_hist.shape[0] != sensor.shape[0]:
      self._eval_hist = sensor.unsqueeze(1).repeat(1, hist_len, 1)
    elif hist_len > 1:
      shifted = torch.cat([self._eval_hist[:, 1:], sensor.unsqueeze(1)], dim=1)
      self._eval_hist = torch.where(reset.view(-1, 1, 1), sensor.unsqueeze(1), shifted)
    else:
      self._eval_hist = sensor.unsqueeze(1)

    _, actor_goal = rep.compute_wm_goal(
      self.motion, self.motion_cmd.time_steps, aux_state
    )
    return self.deploy_actor.act_motion(self._eval_hist, actor_goal)

  def train(self) -> None:
    obs, _ = self.env.reset()
    self._seed_sim_history(obs)

    should_train = _Ratio(
      self.env.num_envs
      / self._wm_cfg.num_batches
      / self._wm_cfg.batch_size
      / self._wm_cfg.horizon
      * self.config.replay_ratio
    )
    log_every_iters = (
      self.log_interval // self.env.num_envs
      if self.log_interval >= self.env.num_envs
      else 50
    )

    ep_rew = torch.zeros(self.env.num_envs, device=self.device)
    ep_len = torch.zeros(self.env.num_envs, device=self.device)
    rewbuffer: deque[float] = deque(maxlen=100)
    loss_dict: dict[str, torch.Tensor] = {}
    self.start_time = time.time()
    t_start = time.time()
    wm_time = 0.0
    pi_time = 0.0
    step_iter = 0
    compiled_logged = False

    while self.global_step < self.config.learning_steps:
      step_iter += 1
      obs, rewards, dones = self._step_env(obs)
      self.global_step += self.env.num_envs
      ep_rew += rewards.to(self.device)
      ep_len += 1.0
      if dones.any():
        rewbuffer.extend(ep_rew[dones].tolist())
        self.episode_lengths.extend(ep_len[dones].tolist())
        ep_rew[dones] = 0.0
        ep_len[dones] = 0.0

      for _ in range(should_train(step_iter - 1)):
        if self.replay_buffer.num_transitions < self._wm_cfg.horizon:
          continue
        if not compiled_logged and torch.device(self.device).type == "cuda":
          logger.info(
            "Compiling SuperMimic world-model & policy updates (first update takes ~45s)..."
          )
          compiled_logged = True
        data = (
          self.replay_buffer.sample(self._wm_cfg.horizon, self._wm_cfg.batch_size)
          for _ in range(self._wm_cfg.num_batches)
        )
        starts = (
          sample_start(
            self.replay_buffer,
            self.config.history_length,
            self._policy_cfg.batch_size,
          )
          for _ in range(self._policy_cfg.num_batches)
        )
        t0 = time.time()
        loss_dict.update(self.world_model_learner.update(data))
        wm_time += time.time() - t0
        t1 = time.time()
        loss_dict.update(self.policy_learner.update(starts))
        if self.ema_actor is not None:
          self._update_ema()
        pi_time += time.time() - t1

      if step_iter % log_every_iters == 0 or self.global_step >= self.config.learning_steps:
        learning_time = wm_time + pi_time
        losses_buffer = {
          k: [float(v.item()) if torch.is_tensor(v) else float(v)]
          for k, v in loss_dict.items()
        }
        if rewbuffer:
          losses_buffer["mean_reward"] = [statistics.mean(rewbuffer)]
        self._log_training_metrics(
          step=self.global_step,
          losses_buffer=losses_buffer,
          collection_time=time.time() - t_start - learning_time,
          learning_time=learning_time,
          log_interval=min(step_iter, log_every_iters),
          total_timesteps=self.config.learning_steps,
          title="SuperMimic Training",
          use_rich=self.config.use_rich_logging,
        )
        wm_time = 0.0
        pi_time = 0.0
        t_start = time.time()

      self._maybe_save_checkpoint(self.global_step)

  def save(self, path: str | Path, global_step: int = 0, **_kwargs: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    robot = self.env.scene["robot"]
    action_term = self.action_manager.get_term(self.action_manager.active_terms[0])
    critic = getattr(self.policy_learner, "critic", None)
    payload = {
      "step": global_step // max(self.env.num_envs, 1),
      "global_step": global_step,
      "cfg": asdict(self.config),
      "actor": {k: v.cpu() for k, v in self.deploy_actor.state_dict().items()},
      # The live actor, to resume training; "actor" holds the average.
      "actor_live": {k: v.cpu() for k, v in self.actor.state_dict().items()},
      "world_model": {
        k: {pk: pv.cpu() for pk, pv in v.items()}
        for k, v in self._wm.bundle().items()
      },
      "critic": (
        {k: v.cpu() for k, v in critic.state_dict().items()}
        if critic is not None
        else None
      ),
      "meta": {
        "joint_names": list(robot.joint_names),
        "action_joint_names": list(getattr(action_term, "_target_names", ())),
        "tracked_body_names": list(self.motion_cmd.cfg.body_names),
        "anchor_body_name": self.motion_cmd.cfg.anchor_body_name,
        "num_full_state": self._representation.full_state_dim,
        "num_goals": self._num_goals,
        "num_actions": self._num_actions,
      },
      "metadata": dict(self._metadata),
    }
    torch.save(payload, path)
    if self.export_onnx_on_save:
      self._export_onnx(Path(path).with_suffix(".onnx"))

  def load(self, path: str | Path, inference_only: bool = False) -> dict[str, Any]:
    ck = torch.load(path, map_location=self.device, weights_only=False)
    # Inference runs the saved (averaged) actor; resuming continues the live one.
    live = ck["actor"] if inference_only else ck.get("actor_live", ck["actor"])
    # A checkpoint trained with policy_ref_action carries its buffers: use them.
    for actor in (self.actor, self.ema_actor):
      if actor is not None and "ref_ids" in live and actor.ref_ids is None:
        actor.set_reference_action(live["ref_ids"], live["ref_q0"], live["ref_scale"])
    self.actor.load_state_dict(live)
    if self.ema_actor is not None:
      self.ema_actor.load_state_dict(ck["actor"])
    if not inference_only:
      if "world_model" in ck and ck["world_model"] is not None:
        self._wm.load_bundle(ck["world_model"])
      critic = getattr(self.policy_learner, "critic", None)
      if critic is not None and ck.get("critic") is not None:
        critic.load_state_dict(ck["critic"])
    self._eval_hist = None
    step = int(ck.get("global_step", ck.get("step", 0)))
    self.global_step = step
    return {"global_step": step, "meta": ck.get("meta", {})}
