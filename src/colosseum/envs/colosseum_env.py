"""ColosseumEnv: the environment class of all colosseum tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Callable, ClassVar

import torch
import tyro
from loguru import logger
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.types import VecEnvStepReturn
from mjlab.utils.nan_guard import NanGuard


@dataclass(kw_only=True)
class ColosseumEnvCfg(ManagerBasedRlEnvCfg):
  """Configuration for ColosseumEnv."""

  class_type: ClassVar[type[ColosseumEnv]]

  action_clip: float | None = None
  """Symmetric bound in rad on each joint's target deviation (raw * scale), applied to
  the raw policy output. ``None`` disables it."""

  raw_action_clip: float | None = None
  """Symmetric bound on the raw joint_pos action, before any scaling. ``None`` disables it."""

  viz_callbacks: Annotated[list[tuple[str, Callable]], tyro.conf.Suppress] = field(
    default_factory=list
  )
  """(name, factory) pairs registered into manager_visualizers."""


class ColosseumEnv(ManagerBasedRlEnv):
  cfg: ColosseumEnvCfg  # type: ignore[override]

  def get_observations(self) -> dict:
    return self.observation_manager.compute()

  def setup_manager_visualizers(self) -> None:
    super().setup_manager_visualizers()
    for name, factory in getattr(self.cfg, "viz_callbacks", []):
      self.manager_visualizers[name] = factory(self)

  def step(self, action: torch.Tensor) -> VecEnvStepReturn:
    if self.cfg.raw_action_clip is not None:
      # Further action terms after joint_pos are left unclamped.
      n = self.action_manager.get_term("joint_pos").action_dim
      clip = self.cfg.raw_action_clip
      action = torch.cat([action[..., :n].clamp(-clip, clip), action[..., n:]], dim=-1)
    if self.cfg.action_clip is not None:
      bound = getattr(self, "_action_clip_bound", None)
      if bound is None:
        bound = self.cfg.action_clip / self.action_manager.get_term("joint_pos").scale
        # Further action terms after joint_pos are left unclamped.
        total = self.action_manager.total_action_dim
        if bound.shape[-1] < total:
          pad = torch.full((*bound.shape[:-1], total - bound.shape[-1]), float("inf"), device=bound.device)
          bound = torch.cat([bound, pad], dim=-1)
        self._action_clip_bound = bound
      action = action.clamp(-bound, bound)
    obs, rew, terminated, truncated, extras = super().step(action)
    bad = self._nonfinite_envs(obs, rew)
    if bad.any():
      bad_ids = bad.nonzero(as_tuple=False).squeeze(-1)
      logger.warning(
        f"Post-forward NaN/Inf in {len(bad_ids)} env(s) (first={bad_ids[:5].tolist()}); resetting."
      )
      rew = torch.where(torch.isfinite(rew), rew, torch.zeros_like(rew))
      terminated = terminated | bad
      self.reset_buf |= bad
      self.reset_terminated |= bad
      if self.cfg.auto_reset:
        prev_log = dict(self.extras.get("log", {}))
        self._reset_idx(bad_ids)
        self.scene.write_data_to_sim(env_ids=bad_ids)
        self.sim.forward()
        self.command_manager.compute(dt=0.0, env_ids=bad_ids)
        self.sim.sense()
        self.obs_buf = self.observation_manager.compute(update_history=True, env_ids=bad_ids)
        if prev_log:
          self.extras["log"] = {**self.extras["log"], **prev_log}
        obs = self.obs_buf
    return obs, rew, terminated, truncated, extras

  def _nonfinite_envs(self, obs: dict, rew: torch.Tensor) -> torch.Tensor:
    bad = NanGuard.detect_nans(self.sim.data) | ~torch.isfinite(rew)
    for v in obs.values():
      if isinstance(v, torch.Tensor):
        bad |= ~torch.isfinite(v).reshape(v.shape[0], -1).all(dim=-1)
    return bad


ColosseumEnvCfg.class_type = ColosseumEnv
