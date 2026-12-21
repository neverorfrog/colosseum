# Parts adapted from rsl_rl (github.com/leggedrobotics/rsl_rl, BSD-3-Clause, Copyright (c) ETH
# Zurich, NVIDIA CORPORATION & AFFILIATES) and holosoma (github.com/amazon-far/holosoma,
# Apache-2.0); modified.
"""Proximal Policy Optimization (PPO).

On-policy actor-critic, with rsl_rl's update math (GAE, clipped surrogate and value
loss, adaptive-KL learning rate, per-network grad clip, raw obs in the buffer and one
normalizer update after learning). Integrates with BaseAlgorithm for checkpoints,
logging and episode tracking.

Extensions (``extension.py``, e.g. the AMP style reward) reshape the reward after
each env step and train their own networks after each PPO update.
"""

from __future__ import annotations

import re
import statistics
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from loguru import logger
from mjlab.envs import ManagerBasedRlEnv

from colosseum.algorithm.base_algorithm import BaseAlgorithm, ObsType
from colosseum.algorithm.ppo.extension import AlgorithmExtension
from colosseum.algorithm.ppo.networks import PpoActor, PpoValueNet
from colosseum.algorithm.normalization import (
  EmpiricalNormalization,
  IdentityNormalizer,
)
from colosseum.algorithm.ppo.rollout_buffer import RolloutBuffer
from colosseum.config.types.algorithm import PpoConfig, register_algorithm
from colosseum.mdp.symmetry import (
  TermMirrorSpec,
  augment_actions,
  augment_obs,
  build_symmetry_spec,
  mirror_obs,
)
from colosseum.utils.logger import extract_episode_metrics
from colosseum.utils.torch import get_obs_dims


def _lr_bounds(lr: float) -> tuple[float, float]:
  return (min(lr, 1e-5), max(lr, 1e-2))


@register_algorithm("ppo", config_class=PpoConfig)
class PPO(BaseAlgorithm):
  """On-policy PPO (RSL-RL-inspired).

  Training loop per iteration:
  1. Collect num_steps_per_env steps from all envs -> rollout buffer
  2. Compute GAE returns and advantages
  3. For num_learning_epochs, shuffle and iterate mini-batches:
     a. Re-evaluate actor log_prob and entropy for stored (obs, action)
     b. Compute KL divergence -> adapt learning rate (if desired_kl set)
     c. Compute surrogate clip loss + value clip loss + entropy bonus
     d. Backward + grad clip + step (separate actor/critic optimizers)
  4. Clear rollout buffer
  5. Log metrics
  6. Maybe save checkpoint
  """

  def __init__(
    self,
    config: PpoConfig,
    env: ManagerBasedRlEnv,
    device: str | torch.device,
    log_fn: Callable[[dict[str, float], int], None],
    log_interval: int,
  ) -> None:
    device = (
      device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    super().__init__(
      config=config,
      env=env,
      device=device,
      log_fn=log_fn,
      log_interval=log_interval,
    )
    self.extensions: list[AlgorithmExtension] = []

    # Multi-critic reward groups before networks/buffer (both size on it).
    self._setup_reward_groups()

    self._build_networks()
    self._synchronize_model_weights(self.actor, self.value_net)
    self._build_optimizers()
    self._build_rollout_buffer()
    self._build_normalizer()

    # Symmetry (holosoma-style left-right mirror equivariance)
    self._setup_symmetry()

    self.episode_length_buf = torch.zeros(self.env.num_envs, device=self.device)

    # Rolling mean episode return (RSL-RL style): accumulate per-env reward each step,
    # push the episode total to a deque when the episode ends.
    self.rewbuffer: deque[float] = deque(maxlen=50)
    self.cur_reward_sum = torch.zeros(self.env.num_envs, device=self.device)

  # ------------------------------------------------------------------ #
  # Construction
  # ------------------------------------------------------------------ #

  def _setup_reward_groups(self) -> None:
    """Resolve config.reward_groups (multi-critic): env groups, whose patterns must
    cover every active reward term, then the extensions' own groups.

    ``_group_idx`` holds the term indices of each env group; ``_group_names`` and
    ``_group_coefs`` cover all groups and stay empty with a single critic.
    """
    assert isinstance(self.config, PpoConfig)
    groups = self.config.reward_groups
    self._group_names: list[str] = []
    self._group_idx: list[torch.Tensor] = []
    self._group_coefs: list[float] = []
    self._group_adv_stds: dict[str, float] = {}
    self._num_reward_groups = 1
    if not groups:
      return

    term_names = list(self.env.reward_manager.active_terms)
    indices: dict[str, list[int]] = {g: [] for g in groups}
    unmatched = []
    for i, name in enumerate(term_names):
      group = next((g for g, pats in groups.items() if any(re.fullmatch(p, name) for p in pats)), None)
      if group is None:
        unmatched.append(name)
      else:
        indices[group].append(i)
    if unmatched:
      raise ValueError(f"Reward terms in no reward group: {unmatched}")
    for g, idx in indices.items():
      if not idx:
        logger.warning(f"Reward group '{g}' matched no active reward terms")

    self._group_names = [*indices, *self._extension_reward_groups()]
    coefs = self.config.reward_group_coefs or {}
    unknown = set(coefs) - set(self._group_names)
    if unknown:
      raise ValueError(f"reward_group_coefs names unknown groups {sorted(unknown)}; groups: {self._group_names}")
    self._group_idx = [torch.tensor(idx, dtype=torch.long, device=self.device) for idx in indices.values()]
    self._group_coefs = [float(coefs.get(g, 1.0)) for g in self._group_names]
    self._num_reward_groups = len(self._group_names)
    logger.info(
      "Multi-critic reward groups: "
      + ", ".join(f"{g}={[term_names[i] for i in idx]}" for g, idx in indices.items())
      + "".join(f", {g}=<extension>" for g in self._group_names[len(indices):])
    )

  def _extension_reward_groups(self) -> list[str]:
    """Names of the critic groups the extensions add, in order (each extension with
    ``reward_group`` set returns its column from ``process_env_step``)."""
    return []

  def _build_networks(self) -> None:
    assert isinstance(self.config, PpoConfig)

    self.obs_dim = get_obs_dims(self.env)
    self.actor_obs_dim = self.obs_dim["actor"]
    self.critic_obs_dim = self.obs_dim["critic"]
    self.action_dim = int(np.prod(self.env.single_action_space.shape))

    self.actor = PpoActor(self.actor_obs_dim, self.action_dim, self.config.actor).to(self.device)
    self.value_net = PpoValueNet(
      self.critic_obs_dim, self.config.critic, num_outputs=self._num_reward_groups
    ).to(self.device)

  def _build_optimizers(self) -> None:
    """AdamW optimizers keyed by name, each with its adaptive learning rate:
    ``actor`` and ``critic`` (separate), or one ``policy`` over both (single)."""
    cfg = self.config
    assert isinstance(cfg, PpoConfig)
    actor_params, critic_params = list(self.actor.parameters()), list(self.value_net.parameters())
    if cfg.optimizer == "single":
      params = {"policy": actor_params + critic_params}
      self.learning_rates = {"policy": float(cfg.actor_learning_rate)}
    else:
      params = {"actor": actor_params, "critic": critic_params}
      self.learning_rates = {
        "actor": float(cfg.actor_learning_rate),
        "critic": float(cfg.critic_learning_rate),
      }
    self.learning_rate_bounds = {name: _lr_bounds(lr) for name, lr in self.learning_rates.items()}
    self.optimizers = {
      name: optim.AdamW(p, lr=self.learning_rates[name], weight_decay=cfg.weight_decay)
      for name, p in params.items()
    }

  def _build_rollout_buffer(self) -> None:
    assert isinstance(self.config, PpoConfig)
    self.rollout_buffer = RolloutBuffer(
      num_envs=self.env.num_envs,
      num_steps=self.config.num_steps_per_env,
      actor_obs_dim=self.actor_obs_dim,
      critic_obs_dim=self.critic_obs_dim,
      action_dim=self.action_dim,
      device=self.device,
      num_reward_groups=self._num_reward_groups,
    )

  def _setup_symmetry(self) -> None:
    """Build the actor/critic mirror specs (single "actor" group)."""
    assert isinstance(self.config, PpoConfig)
    self._actor_sym_spec: list[TermMirrorSpec] | None = None
    self._critic_sym_spec: list[TermMirrorSpec] | None = None
    self._action_mirror_fn = None
    self._use_symmetry = False

    if (
      self.config.symmetry_loss_coef > 0.0
      or self.config.symmetry_critic_coef > 0.0
      or self.config.symmetry_data_augmentation
    ):
      self._use_symmetry = True
      obs_manager = self.env.observation_manager
      self._actor_sym_spec = build_symmetry_spec(obs_manager, "actor")
      self._critic_sym_spec = build_symmetry_spec(obs_manager, "critic")
      if "actions" in obs_manager.active_terms.get("actor", []):
        actions_cfg = obs_manager.get_term_cfg("actor", "actions")
        self._action_mirror_fn = getattr(actions_cfg, "mirror_fn", None)

  def _build_normalizer(self) -> None:
    assert isinstance(self.config, PpoConfig)
    if not self.config.obs_normalization:
      self.actor_obs_normalizer = IdentityNormalizer()
      self.critic_obs_normalizer = IdentityNormalizer()
    else:
      self.actor_obs_normalizer = EmpiricalNormalization(
        shape=self.actor_obs_dim,
        device=self.device,
      )
      self.critic_obs_normalizer = EmpiricalNormalization(
        shape=self.critic_obs_dim,
        device=self.device,
      )

  # ------------------------------------------------------------------ #
  # Training loop
  # ------------------------------------------------------------------ #

  def train(self) -> None:
    """Main PPO training loop."""
    self._ppo_loop()
    self.env.close()

  def _ppo_loop(
    self, title: str = "PPO Training", total_steps: int | None = None
  ) -> None:
    """Inner PPO training loop without env.close(). Called by train() and pipeline scripts."""
    assert isinstance(self.config, PpoConfig)

    self.start_time = time.time()

    losses_buffer: dict[str, list[float]] = defaultdict(list)
    collection_time_sum = 0.0
    learning_time_sum = 0.0

    self.actor.train()
    self.value_net.train()

    total_timesteps = (
      total_steps if total_steps is not None else self.config.learning_steps
    )
    # Each rank collects num_envs rollouts, so the transitions actually seen
    # per iteration scale with world_size (num_envs is not split across ranks).
    steps_per_iter = (
      self.config.num_steps_per_env * self.env.num_envs * self.world_size
    )
    num_iterations = total_timesteps // steps_per_iter
    display_total = self.global_step + total_timesteps

    log_interval_iters = max(1, self.log_interval // steps_per_iter)

    logger.info("=" * 80)
    logger.info(f"Starting {title}")
    logger.info(f"Step range:   {self.global_step} → {display_total}")
    logger.info(f"Additional:   {total_timesteps}")
    logger.info(f"Steps per iteration: {steps_per_iter}")
    logger.info(f"Num iterations: {num_iterations}")
    logger.info(
      f"Log interval: {self.log_interval} env steps ({log_interval_iters} iterations)"
    )
    logger.info("=" * 80)

    obs_dict, _ = self.env.reset(seed=self.seed)

    # Randomize initial episode lengths (RSL-RL pattern) so environments
    # reset at different times, providing more diverse early data
    if hasattr(self.env, "episode_length_buf"):
      max_ep_len = int(self.env.max_episode_length)
      self.env.episode_length_buf = torch.randint_like(
        self.env.episode_length_buf, high=max_ep_len
      )

    def log(interval: int) -> None:
      if len(self.rewbuffer) > 0:
        losses_buffer["mean_reward"].append(statistics.mean(self.rewbuffer))
      self._log_training_metrics(
        step=self.global_step,
        losses_buffer=losses_buffer,
        collection_time=collection_time_sum,
        learning_time=learning_time_sum,
        log_interval=interval,
        total_timesteps=display_total,
        title=title,
        use_rich=self.config.use_rich_logging,
        steps_per_log_step=self.config.num_steps_per_env,
      )

    for iteration in range(1, num_iterations + 1):
      start_collect = time.perf_counter()
      obs_dict = self._collect_rollout(obs_dict)
      collection_time_sum += time.perf_counter() - start_collect

      start_learn = time.perf_counter()
      for k, v in self._learning_step().items():
        losses_buffer[k].append(v)
      learning_time_sum += time.perf_counter() - start_learn

      self.global_step += steps_per_iter
      self._maybe_save_checkpoint(self.global_step)

      if iteration % log_interval_iters == 0:
        log(log_interval_iters)
        losses_buffer.clear()
        collection_time_sum = 0.0
        learning_time_sum = 0.0

    # Flush remaining metrics at end of loop (handles short runs where the
    # log interval exceeds the total step count).
    if losses_buffer:
      log(num_iterations)

  # ------------------------------------------------------------------ #
  # Rollout
  # ------------------------------------------------------------------ #

  def _group_rewards(
    self, rewards: torch.Tensor, columns: dict[str, torch.Tensor]
  ) -> torch.Tensor:
    """(N, G) rewards: the (extension-reshaped) reward with a single critic; else one
    column per env group from the reward manager's per-term rewards, then the
    extensions' columns."""
    if not self._group_names:
      return rewards.unsqueeze(-1)
    terms = self.env.reward_manager.term_rewards
    env_cols = [terms[:, idx].sum(dim=-1) for idx in self._group_idx]
    ext_cols = [columns[g] for g in self._group_names[len(self._group_idx):]]
    return torch.stack(env_cols + ext_cols, dim=-1)

  def _global_std(self, x: torch.Tensor) -> float:
    """Std of ``x`` over all GPUs (this GPU's unbiased std when not distributed)."""
    if not self.is_distributed:
      return float(x.std().item())
    stats = torch.stack([x.mean(), (x**2).mean()])
    torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
    mean, sq_mean = stats / self.world_size
    return float((sq_mean - mean**2).clamp(min=0.0).sqrt().item())

  def _combine_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
    """Normalize advantages per reward group and sum to a single column.

    Single critic: global normalization. Multi-critic (MCAL): each group's advantage
    is normalized on its own, scaled by its coefficient, and summed, so each group
    contributes a comparable gradient scale whatever its raw reward magnitude. Groups
    with near-zero variance are passed through unnormalized (no amplified noise).
    """
    if not self._group_names:
      return self._normalize_advantages_multi_gpu(advantages)
    combined = torch.zeros_like(advantages[..., :1])
    overrides = getattr(self.env, "reward_group_coef_overrides", None)
    for g, name in enumerate(self._group_names):
      col = advantages[..., g : g + 1]
      std = self._global_std(col)
      self._group_adv_stds[name] = std
      if std > 1e-6:
        col = self._normalize_advantages_multi_gpu(col)
      coef = float(overrides[name]) if overrides and name in overrides else self._group_coefs[g]
      combined += coef * col
    return combined

  def _collect_rollout(self, obs_dict: ObsType) -> ObsType:
    """Collect num_steps_per_env steps, fill the rollout buffer, compute advantages."""
    assert isinstance(self.config, PpoConfig)
    self.rollout_buffer.clear()

    with torch.no_grad():
      for _step in range(self.config.num_steps_per_env):
        actor_obs = self.get_actor_obs(obs_dict)
        critic_obs = self.get_critic_obs(obs_dict)
        actions, log_probs, action_means, action_stds = self.actor.act_with_log_prob(
          self.actor_obs_normalizer(actor_obs)
        )
        # action_peak reads the deterministic mean (use_policy_mean): the training-time
        # peak then reflects the deployed policy. Set before env.step, whose
        # MetricsManager reads it.
        self.env.policy_action_mean = action_means
        values = self.value_net(self.critic_obs_normalizer(critic_obs))

        prev_obs_dict = obs_dict
        obs_dict, rewards, terminated, truncated, infos = self.env.step(actions)
        if terminated.is_floating_point():
          dones = torch.clamp(terminated + truncated.float(), 0.0, 1.0)
        else:
          dones = (terminated | truncated).float()

        # Episode returns are logged on the env reward alone (as rsl_rl), before the
        # extensions reshape it and before timeout bootstrapping.
        self.cur_reward_sum += rewards

        env_rewards = rewards
        columns: dict[str, torch.Tensor] = {}
        for ext in self.extensions:
          rewards, column = ext.process_env_step(prev_obs_dict, obs_dict, rewards, dones)
          if column is not None:
            columns[ext.reward_group] = column
        # Group columns come from the reward manager, so nothing may reshape the reward.
        assert not self._group_names or rewards is env_rewards, (
          "an extension reshaped the reward under reward_groups"
        )
        rewards = self._group_rewards(rewards, columns)

        # Timeout bootstrapping with V(s_t), as rsl_rl: the post-step obs of a
        # truncated env is already the next episode's first.
        if not getattr(self.env.cfg, "is_finite_horizon", True):
          rewards = rewards + (
            self.config.gamma * values * truncated.float().unsqueeze(-1)
          )

        self.episode_length_buf += 1
        done_ids = (dones >= 1.0).nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
          self.rewbuffer.extend(self.cur_reward_sum[done_ids].cpu().numpy().tolist())
          self.cur_reward_sum[done_ids] = 0.0
          self.episode_lengths.extend(self.episode_length_buf[done_ids].cpu().numpy().tolist())
          self.episode_length_buf[done_ids] = 0

        hard_terminated = (
          terminated >= 1.0 if terminated.is_floating_point() else terminated
        )
        self.update_episode_counts(hard_terminated, truncated)

        # Only update episode metrics when episodes actually ended
        if "log" in infos and (dones >= 1.0).any():
          self.latest_episode_metrics = extract_episode_metrics(infos["log"])

        # Raw observations in the buffer (RSL-RL): normalized during learning.
        self.rollout_buffer.add(
          actor_obs=actor_obs,
          critic_obs=critic_obs,
          actions=actions,
          rewards=rewards,
          dones=dones,
          values=values,
          log_probs=log_probs,
          action_means=action_means,
          action_stds=action_stds,
        )

      last_values = self.value_net(self.critic_obs_normalizer(self.get_critic_obs(obs_dict)))

    self.rollout_buffer.compute_returns_and_advantages(
      last_values=last_values,
      gamma=self.config.gamma,
      lam=self.config.lam,
      normalize_advantage=False,
    )
    # Global (multi-GPU consistent) normalization with one critic; per reward group,
    # then coefficient-weighted sum, with several.
    self.rollout_buffer.advantages = self._combine_advantages(self.rollout_buffer.advantages)
    return obs_dict

  # ------------------------------------------------------------------ #
  # Update
  # ------------------------------------------------------------------ #

  def _adapt_learning_rates(self, kl_mean: float) -> None:
    """rsl_rl's adaptive-KL rule on every optimizer, within its bounds."""
    cfg = self.config
    assert isinstance(cfg, PpoConfig)
    if cfg.schedule != "adaptive" or cfg.desired_kl is None:
      return
    for name, opt in self.optimizers.items():
      lo, hi = self.learning_rate_bounds[name]
      if kl_mean > cfg.desired_kl * 2.0:
        self.learning_rates[name] = max(lo, self.learning_rates[name] / 1.5)
      elif kl_mean < cfg.desired_kl / 2.0 and kl_mean > 0.0:
        self.learning_rates[name] = min(hi, self.learning_rates[name] * 1.5)
      for g in opt.param_groups:
        g["lr"] = self.learning_rates[name]

  def _learning_step(self) -> dict[str, float]:
    """PPO update epochs over minibatches, then the extensions'. Returns mean metrics."""
    cfg = self.config
    assert isinstance(cfg, PpoConfig)
    augment = (
      self._use_symmetry
      and cfg.symmetry_data_augmentation
      and self._action_mirror_fn is not None
    )
    symmetry = self._use_symmetry and self._action_mirror_fn is not None
    critic_only = self.global_step < cfg.critic_warmup_steps
    if critic_only and cfg.optimizer == "single":
      raise ValueError("critic_warmup_steps needs separate actor and critic optimizers")
    totals: dict[str, float] = defaultdict(float)
    num_updates = 0

    generator = self.rollout_buffer.mini_batch_generator(
      num_mini_batches=cfg.num_mini_batches,
      num_epochs=cfg.num_learning_epochs,
    )
    for batch in generator:
      n = batch["actions"].shape[0]
      returns = batch["returns"]
      advantages = batch["advantages"]
      old_log_probs = batch["old_log_probs"].squeeze(-1)
      target_values = batch["values"]
      critic_obs_raw = batch["critic_obs"]
      if augment:
        critic_obs_raw = augment_obs(critic_obs_raw, self._critic_sym_spec)
        old_log_probs = old_log_probs.repeat(2)
        target_values = target_values.repeat(2, 1)
        advantages = advantages.repeat(2, 1)
        returns = returns.repeat(2, 1)
      critic_obs = self.critic_obs_normalizer(critic_obs_raw)

      actor_obs_raw, actions = batch["actor_obs"], batch["actions"]
      if augment:
        # Mirror raw obs, then normalize: the normalizer stats are not mirror-symmetric.
        actor_obs_raw = augment_obs(actor_obs_raw, self._actor_sym_spec)
        actions = augment_actions(actions, self._action_mirror_fn)
      actor_obs = self.actor_obs_normalizer(actor_obs_raw)
      log_probs, entropy = self.actor.evaluate(actor_obs, actions)
      entropy = entropy[:n]
      new_values = self.value_net(critic_obs)

      # KL on the original half (holosoma), rsl_rl's analytic formula.
      with torch.inference_mode():
        mu = self.actor.forward(actor_obs)[:n]
        sigma = torch.clamp(self.actor.std, min=self.actor.min_noise_std).expand_as(mu)
        kl = torch.distributions.kl_divergence(
          torch.distributions.Normal(batch["old_action_means"], batch["old_action_stds"]),
          torch.distributions.Normal(mu, sigma),
        ).sum(dim=-1)

      symmetry_loss = torch.tensor(0.0, device=self.device)
      if symmetry and cfg.symmetry_loss_coef > 0.0:
        if augment:
          mu_full = self.actor.forward(actor_obs.detach())
          symmetry_loss = F.mse_loss(mu_full[n:], self._action_mirror_fn(mu_full[:n]))
        else:
          mu_original = self.actor.forward(actor_obs.detach())
          mirrored = self.actor_obs_normalizer(mirror_obs(actor_obs_raw, self._actor_sym_spec))
          symmetry_loss = F.mse_loss(self.actor.forward(mirrored), self._action_mirror_fn(mu_original))

      kl_mean = self._distributed_mean_scalar(float(kl.mean().item()))
      if not critic_only:
        self._adapt_learning_rates(kl_mean)

      # --- Surrogate loss (PPO-clip) ---
      advantages = advantages.squeeze(-1)
      ratio = torch.exp(log_probs - old_log_probs)
      surrogate = -advantages * ratio
      surrogate_clipped = -advantages * torch.clamp(
        ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      # --- Value loss ---
      if cfg.use_clipped_value_loss:
        value_clipped = target_values + torch.clamp(
          new_values - target_values, -cfg.clip_param, cfg.clip_param
        )
        value_loss = torch.max(
          (new_values - returns).pow(2), (value_clipped - returns).pow(2)
        ).mean()
      else:
        value_loss = (returns - new_values).pow(2).mean()

      symmetry_critic_loss = torch.tensor(0.0, device=self.device)
      if symmetry and cfg.symmetry_critic_coef > 0.0:
        if augment:
          symmetry_critic_loss = F.mse_loss(new_values[:n], new_values[n:])
        else:
          mirrored_raw = mirror_obs(critic_obs_raw, self._critic_sym_spec)
          val_mirrored = self.value_net(self.critic_obs_normalizer(mirrored_raw))
          symmetry_critic_loss = F.mse_loss(new_values, val_mirrored)

      loss = (
        surrogate_loss
        + cfg.value_loss_coef * value_loss
        - cfg.entropy_coef * entropy.mean()
        + cfg.symmetry_loss_coef * symmetry_loss
        + cfg.symmetry_critic_coef * symmetry_critic_loss
      )

      for opt in self.optimizers.values():
        opt.zero_grad()
      # NaN/Inf loss (from NaN rewards/advantages) would corrupt the parameters:
      # skip the minibatch, on every rank or none (a rank skipping alone leaves the
      # others in the gradient all-reduce, NCCL watchdog abort).
      finite = torch.isfinite(loss).float()
      if self.is_distributed:
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
      if finite.item() == 0.0:
        continue

      loss.backward()
      for opt in self.optimizers.values():
        self._distributed_average_optimizer_grads(opt)
      # Second-layer guard: sanitize any residual NaN gradients before clipping.
      actor_params = list(self.actor.parameters())
      for p in actor_params + list(self.value_net.parameters()):
        if p.grad is not None:
          p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
      torch.nn.utils.clip_grad_norm_(actor_params, max_norm=cfg.max_grad_norm)
      torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=cfg.max_grad_norm)
      for name, opt in self.optimizers.items():
        if not (critic_only and name == "actor"):
          opt.step()

      totals["surrogate_loss"] += surrogate_loss.item()
      totals["value_loss"] += value_loss.item()
      totals["entropy"] += entropy.mean().item()
      totals["kl"] += kl_mean
      # Mean over minibatches: the adaptive rule saws within an iteration, the end value is its low.
      for name, lr in self.learning_rates.items():
        totals[f"{name}_learning_rate"] += lr
      totals["symmetry_actor_loss"] += symmetry_loss.item()
      totals["symmetry_critic_loss"] += symmetry_critic_loss.item()
      num_updates += 1

    keys = list(totals)
    if self.is_distributed:
      summed = self._distributed_sum_vector([totals[k] for k in keys] + [float(num_updates)])
      totals = defaultdict(float, zip(keys, summed[:-1]))
      num_updates = int(summed[-1])
    denom = max(num_updates, 1)
    means = {k: totals[k] / denom for k in keys}

    if cfg.obs_normalization:
      self._update_normalizers_from_rollout()
    self.rollout_buffer.clear()

    if not self._use_symmetry:
      means.pop("symmetry_actor_loss", None)
      means.pop("symmetry_critic_loss", None)
    loss_dict = dict(means)
    # Raw (pre-normalization) advantage std per reward group: shows whether each
    # critic's signal is alive.
    for name, v in self._group_adv_stds.items():
      loss_dict[f"adv_std_{name}"] = v
    for ext in self.extensions:
      loss_dict.update(ext.update())
    if torch.device(self.device).type == "cuda":
      loss_dict.update(self._gpu_memory_metrics())
    return loss_dict

  def _gpu_memory_metrics(self) -> dict[str, float]:
    """Torch's live, per-iteration peak and cached memory, and the whole device's use
    (Warp included), in GB. Resets the peak for the next iteration."""
    gb = 1024**3
    free, total = torch.cuda.mem_get_info(self.device)
    out = {
      "perf/gpu_allocated_gb": torch.cuda.memory_allocated(self.device) / gb,
      "perf/gpu_peak_gb": torch.cuda.max_memory_allocated(self.device) / gb,
      "perf/gpu_reserved_gb": torch.cuda.memory_reserved(self.device) / gb,
      "perf/gpu_device_used_gb": (total - free) / gb,
    }
    torch.cuda.reset_peak_memory_stats(self.device)
    return out

  def _update_normalizers_from_rollout(self) -> None:
    """Fold the finished rollout's raw obs into the normalizers (after learning)."""
    buf = self.rollout_buffer
    self.actor_obs_normalizer.update(buf.actor_obs.flatten(0, 1))
    self.critic_obs_normalizer.update(buf.critic_obs.flatten(0, 1))

  # ------------------------------------------------------------------ #
  # Evaluation
  # ------------------------------------------------------------------ #

  def _eval_get_action(self, normalized_obs: torch.Tensor) -> torch.Tensor:
    """Deterministic action for PPO evaluation."""
    return self.actor.act_inference(normalized_obs)

  # ------------------------------------------------------------------ #
  # Checkpoint
  # ------------------------------------------------------------------ #

  def save(self, path: str | Path, **extra_state: Any) -> None:
    """Save the checkpoint: policy, critic, optimizers, extensions, ``extra_state``."""
    if "global_step" not in extra_state:
      raise ValueError("global_step must be provided in extra_state")

    state_dict = {
      "actor_state_dict": self.actor.state_dict(),
      "actor_obs_normalizer_state_dict": self.actor_obs_normalizer.state_dict(),
      "value_net_state_dict": self.value_net.state_dict(),
      "critic_obs_normalizer_state_dict": self.critic_obs_normalizer.state_dict(),
      "global_step": extra_state["global_step"],
      "config": self.config,
    }
    for name, opt in self.optimizers.items():
      state_dict[f"{name}_optimizer_state_dict"] = opt.state_dict()
      state_dict[f"{name}_learning_rate"] = self.learning_rates[name]
    for ext in self.extensions:
      state_dict.update(ext.state_dict())
    for key, value in extra_state.items():
      if key not in state_dict:
        state_dict[key] = value
    self._save_checkpoint(path, state_dict)

  def load(
    self, path: str | Path, *, inference_only: bool = False, warm_start: bool = False
  ) -> dict[str, Any]:
    """Load a checkpoint; inference needs only the actor and its normalizer.

    With ``warm_start``, networks and normalizers load while optimizers and learning
    rates stay at the new config's initial values (no decayed LR or stale Adam moments
    for a fine-tune or ``critic_warmup_steps``).
    """
    checkpoint = self._load_checkpoint(path)
    self.actor.load_state_dict(checkpoint["actor_state_dict"])
    self.actor_obs_normalizer.load_state_dict(checkpoint["actor_obs_normalizer_state_dict"])
    if not inference_only:
      self.value_net.load_state_dict(checkpoint["value_net_state_dict"])
      self.critic_obs_normalizer.load_state_dict(checkpoint["critic_obs_normalizer_state_dict"])
      if not warm_start:
        for name, opt in self.optimizers.items():
          key = f"{name}_optimizer_state_dict"
          if key in checkpoint:
            opt.load_state_dict(checkpoint[key])
          self.learning_rates[name] = checkpoint.get(f"{name}_learning_rate", self.learning_rates[name])
      for ext in self.extensions:
        ext.load_state_dict(checkpoint)

    self.global_step = checkpoint["global_step"]
    self._restore_env_step_counter()
    return {
      "global_step": checkpoint["global_step"],
      "metadata": checkpoint.get("metadata", {}),
      "config": checkpoint.get("config"),
    }
