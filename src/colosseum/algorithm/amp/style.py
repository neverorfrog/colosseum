"""AmpStyle — an Adversarial Motion Prior as a PPO extension.

Vanilla PPO learns the task (e.g. velocity-tracked walking) from scratch, while an
AMP discriminator supplies the *style*: an extra ``amp`` observation group feeds a
network trained to tell the policy's motion windows apart from reference clips. Its
score becomes a per-step reward, mixed convexly with the task reward:
``(1 - w) task + w style``, or, with ``reward_groups``, paid as ``style * step_dt`` in a
"style" critic group of its own (``AmpPPO``).

Supported objectives (``amp_loss``):
- ``wgan`` (arXiv:2511.03996): critic bounded by ``tanh(0.4 D)``, WGAN-GP, reward
  ``1 + tanh(0.4 D)``.
- ``wgan_raw``: unbounded WGAN + drift penalty, reward
  ``softplus((D - mu) / sigma)`` standardized per rollout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
import torch.optim as optim
from mjlab.managers.scene_entity_config import SceneEntityCfg

from colosseum.utils.motions import selection
from colosseum.algorithm.amp.discriminator import AMPDiscriminator
from colosseum.algorithm.amp.motion_dataset import AmpMotionDataset
from colosseum.algorithm.amp.replay_buffer import AMPReplayBuffer
from colosseum.algorithm.ppo.extension import AlgorithmExtension
from colosseum.algorithm.normalization import EmpiricalNormalization
from colosseum.algorithm.amp.window_history import WindowHistory
from colosseum.config.types.algorithm import AmpPpoConfig

if TYPE_CHECKING:
  from colosseum.algorithm.ppo import PPO


class AmpStyle(AlgorithmExtension):
  GROUP = "style"

  def __init__(self, algo: PPO, cfg: AmpPpoConfig) -> None:
    assert cfg.optimizer == "separate", "AmpStyle requires optimizer='separate'"
    self.algo, self.cfg = algo, cfg
    self.reward_group = self.GROUP if cfg.reward_groups else None
    self.env, self.device = algo.env, algo.device
    env, device = algo.env, algo.device
    amp_dim = env.observation_manager.group_obs_dim[cfg.amp_obs_group][0]

    joint_ids = None
    if cfg.amp_joint_names is not None:
      sec = SceneEntityCfg("robot", joint_names=cfg.amp_joint_names)
      sec.resolve(env.scene)
      joint_ids = list(sec.joint_ids)
    self.dataset = AmpMotionDataset(
      motion_files=selection(cfg.amp_motions),
      default_joint_pos=env.scene["robot"].data.default_joint_pos[0].detach(),
      device=device,
      anchor_body=cfg.amp_anchor_body,
      joint_ids=joint_ids,
      mirror=cfg.amp_mirror,
      mirror_indices=cfg.amp_mirror_indices,
      mirror_signs=cfg.amp_mirror_signs,
      terms=cfg.amp_state_terms,
      key_bodies=cfg.amp_key_bodies,
      velocity_ranges=cfg.amp_velocity_ranges,
      min_motion=cfg.amp_min_motion,
      history_steps=cfg.amp_history_steps,
      history_stride=cfg.amp_history_stride,
    )
    assert self.dataset.observation_dim == amp_dim, (
      f"AMP obs dim mismatch: env '{cfg.amp_obs_group}' group is {amp_dim}, "
      f"dataset emits {self.dataset.observation_dim}. The amp group and "
      f"the dataset terms must match element-for-element."
    )

    self.discriminator = AMPDiscriminator(
      input_dim=cfg.amp_history_steps * amp_dim,
      hidden_layer_sizes=cfg.amp_discr_hidden_dims,
      device=device,
    )
    algo._synchronize_model_weights(self.discriminator)
    self.optimizer = optim.Adam(
      self.discriminator.parameters(), lr=cfg.amp_learning_rate, weight_decay=cfg.amp_weight_decay
    )
    self.replay = AMPReplayBuffer(
      amp_dim, cfg.amp_replay_buffer_size, device, history_steps=cfg.amp_history_steps
    )
    self.normalizer: EmpiricalNormalization | None = (
      EmpiricalNormalization(shape=amp_dim, device=device) if cfg.obs_normalization else None
    )
    self._history = WindowHistory(cfg.amp_history_steps, cfg.amp_history_stride)

    # wgan_raw: mean/std of D over the latest rollout's windows (reward standardization).
    self.score_mean = torch.zeros((), device=device)
    self.score_std = torch.ones((), device=device)
    self._rollout: list[torch.Tensor] = []
    self._last_reward = 0.0
    self._style_part_sum = torch.zeros((), device=device)
    self._task_part_sum = torch.zeros((), device=device)
    self._part_steps = 0

  def _input(self, windows: torch.Tensor) -> torch.Tensor:
    """Flattened discriminator input from RAW ``(B, K, D)`` windows."""
    x = self.normalizer(windows) if self.normalizer is not None else windows
    return x.flatten(1)

  def _reward(self, d: torch.Tensor) -> torch.Tensor:
    """Style reward of raw scores ``d`` (before ``amp_reward_coef``)."""
    if self.cfg.amp_loss == "wgan_raw":
      return F.softplus((d - self.score_mean) / self.score_std)
    # 1 + tanh score in [0, 2]: a negative style reward pays the policy to fall.
    return 1.0 + torch.tanh(0.4 * d)

  # ------------------------------------------------------------------ #
  # Rollout
  # ------------------------------------------------------------------ #

  def process_env_step(
    self,
    prev_obs: dict[str, torch.Tensor],
    obs: dict[str, torch.Tensor],
    rewards: torch.Tensor,
    dones: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    cfg = self.cfg
    self._history.push(prev_obs[cfg.amp_obs_group], obs[cfg.amp_obs_group], dones)
    keep = self._history.full
    window = self._history.window
    with torch.no_grad():
      amp_reward = self._reward(self.discriminator(self._input(window)).squeeze(-1))
    style = torch.where(keep, cfg.amp_reward_coef * amp_reward, 0.0)
    if keep.any():
      self._rollout.append(window[keep])
      self._last_reward = float(amp_reward[keep].mean().item())

    if self.reward_group is not None:
      style = style * self.env.step_dt
      self._style_part_sum += style.mean()
      self._task_part_sum += rewards.mean()
      self._part_steps += 1
      return rewards, style
    if self.env.cfg.scale_rewards_by_dt:
      style = style * self.env.step_dt
    w = cfg.amp_style_weight
    self._style_part_sum += (w * style).mean()
    self._task_part_sum += ((1.0 - w) * rewards).mean()
    self._part_steps += 1
    return (1.0 - w) * rewards + w * style, None

  # ------------------------------------------------------------------ #
  # Discriminator update
  # ------------------------------------------------------------------ #

  def _loss(self, policy_x: torch.Tensor, expert_x: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Loss plus gradient penalty on flattened inputs, and logging stats."""
    cfg, disc = self.cfg, self.discriminator
    grad_pen = disc.wgan_grad_pen(expert_x, policy_x, lambda_=cfg.amp_grad_pen_lambda)
    if cfg.amp_loss == "wgan_raw":
      policy_mean, expert_mean = disc(policy_x).mean(), disc(expert_x).mean()
      loss = policy_mean - expert_mean + cfg.amp_drift_coef * (0.5 * (policy_mean + expert_mean)).square()
      return loss + grad_pen, {"amp_grad_pen": grad_pen.item()}
    policy_d, expert_d = disc.wgan_score(policy_x), disc.wgan_score(expert_x)
    loss = -expert_d.mean() + policy_d.mean()
    with torch.no_grad():
      policy_raw = disc(policy_x)
      stats = {
        "amp_grad_pen": grad_pen.item(),
        "amp_disc_loss": loss.item(),
        "amp_policy_pred": policy_d.mean().item(),
        "amp_expert_pred": expert_d.mean().item(),
        "amp_raw_score_gap": (disc(expert_x).mean() - policy_raw.mean()).item(),
        "amp_policy_sat_frac": ((0.4 * policy_raw).abs() > 2.0).float().mean().item(),
      }
    return loss + grad_pen, stats

  def update(self) -> dict[str, float]:
    cfg = self.cfg
    current = torch.cat(self._rollout) if self._rollout else None
    self._rollout = []
    if current is not None:
      self.replay.insert_windows(current)

    mbs = self.env.num_envs * cfg.num_steps_per_env // cfg.num_mini_batches
    totals: dict[str, float] = {}
    n = 0
    if current is not None and self.replay.num_samples >= mbs:
      epochs = cfg.amp_num_learning_epochs or cfg.num_learning_epochs
      for _ in range(epochs * cfg.num_mini_batches):
        policy_w = next(self.replay.window_generator(1, mbs))
        expert_w = next(self.dataset.window_generator(1, mbs))
        if cfg.amp_mirror:
          flip = torch.rand(mbs, device=policy_w.device) < 0.5
          policy_w = torch.where(flip[:, None, None], self.dataset.mirror_states(policy_w), policy_w)
        with torch.no_grad():
          policy_x, expert_x = self._input(policy_w), self._input(expert_w)
        loss, stats = self._loss(policy_x, expert_x)
        for k, v in stats.items():
          totals[k] = totals.get(k, 0.0) + v
        n += 1
        if self.normalizer is not None:
          self.normalizer.update(policy_w[:, 0])
          self.normalizer.update(expert_w[:, 0])
        self.optimizer.zero_grad()
        loss.backward()
        self.algo._distributed_average_optimizer_grads(self.optimizer)
        self.optimizer.step()

    out = {k: v / n for k, v in totals.items()} if n else {}
    if current is not None:
      with self._metric_rng(), torch.no_grad():
        if cfg.amp_loss == "wgan_raw":
          out.update(self._update_score_stats(current))
    out["amp_reward"] = self._last_reward
    out.update(self._mix_metrics())
    return out

  def _update_score_stats(self, windows: torch.Tensor) -> dict[str, float]:
    """Standardize the next rollout's reward by the latest windows' scores (wgan_raw)."""

    def score(w: torch.Tensor) -> torch.Tensor:
      return torch.cat([self.discriminator(self._input(wb)).squeeze(-1) for wb in w.split(32768)])

    policy = score(windows)
    if policy.shape[0] >= 2:
      self.score_mean = policy.mean()
      self.score_std = policy.std(unbiased=False).clamp_min(1e-2)
    expert = next(self.dataset.window_generator(1, windows.shape[0]))
    return {"amp_score_gap_train": (score(expert).mean() - policy.mean()).item()}

  def _metric_rng(self):
    """Fork RNG so diagnostic metrics do not alter training randomness."""
    device = torch.device(self.device)
    return torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])

  def _mix_metrics(self) -> dict[str, float]:
    """Mean style and task parts since the last call (then reset)."""
    steps = max(self._part_steps, 1)
    style_part = self._style_part_sum.item() / steps
    task_part = self._task_part_sum.item() / steps
    self._style_part_sum.zero_()
    self._task_part_sum.zero_()
    self._part_steps = 0
    return {
      "amp_style_part": style_part,
      "amp_task_part": task_part,
      "amp_style_task_ratio": style_part / (abs(task_part) + 1e-8),
    }

  # ------------------------------------------------------------------ #
  # Checkpoint
  # ------------------------------------------------------------------ #

  def state_dict(self) -> dict[str, Any]:
    state: dict[str, Any] = {
      "amp_discriminator_state_dict": self.discriminator.state_dict(),
      "amp_score_stats": torch.stack((self.score_mean, self.score_std)),
      "amp_optimizer_state_dict": self.optimizer.state_dict(),
    }
    if self.normalizer is not None:
      state["amp_normalizer_state_dict"] = self.normalizer.state_dict()
    return state

  def load_state_dict(self, checkpoint: dict[str, Any]) -> None:
    self.discriminator.load_state_dict(checkpoint["amp_discriminator_state_dict"])
    if checkpoint.get("amp_score_stats") is not None:
      stats = checkpoint["amp_score_stats"].to(self.device).reshape(2, -1)[:, 0]
      self.score_mean, self.score_std = stats[0].clone(), stats[1].clone()
    if "amp_optimizer_state_dict" in checkpoint:
      self.optimizer.load_state_dict(checkpoint["amp_optimizer_state_dict"])
    if self.normalizer is not None and "amp_normalizer_state_dict" in checkpoint:
      self.normalizer.load_state_dict(checkpoint["amp_normalizer_state_dict"])
