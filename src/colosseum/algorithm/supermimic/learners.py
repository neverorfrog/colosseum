# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""World-model and BPTT / actor-critic learners for SuperMimic."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from tensordict import TensorDict

if TYPE_CHECKING:
  from colosseum.algorithm.supermimic.models import Dynamics
  from colosseum.algorithm.supermimic.representations import GenCoordRepresentation
  from colosseum.algorithm.supermimic.world_model_env import WorldModelEnv


def build_optimizers(
  modules: Sequence[nn.Module],
  lr: float,
  betas: tuple[float, float] = (0.9, 0.999),
  device: str = "cpu",
  muon_weight_decay: float = 0.1,
) -> list[torch.optim.Optimizer]:
  """Muon on hidden Linear weights inside ``nn.Sequential``, Adam on the rest."""
  is_cuda = torch.device(device).type == "cuda"
  hidden = [
    linear.weight
    for module in modules
    for seq in module.modules()
    if isinstance(seq, nn.Sequential)
    for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
  ]
  hidden_ids = {id(p) for p in hidden}
  rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]
  if is_cuda:
    adam = torch.optim.Adam(
      rest,
      lr=torch.tensor(lr, device=device),
      betas=betas,
      fused=True,
      capturable=True,
    )
  else:
    adam = torch.optim.Adam(rest, lr=lr, betas=betas)
  if not hidden:
    return [adam]
  if hasattr(torch.optim, "Muon"):
    muon = torch.optim.Muon(
      hidden, lr=lr, weight_decay=muon_weight_decay, adjust_lr_fn="match_rms_adamw"
    )
    return [adam, muon]
  return [
    torch.optim.Adam(
      [p for m in modules for p in m.parameters()],
      lr=torch.tensor(lr, device=device) if is_cuda else lr,
      betas=betas,
      fused=is_cuda,
      capturable=is_cuda,
    )
  ]


def _optimize_step(
  optimizers: Sequence[torch.optim.Optimizer],
  loss: torch.Tensor,
  params: Iterable[torch.Tensor] | None = None,
  max_norm: float | None = None,
  clip_value: float = 0.0,
) -> torch.Tensor | None:
  for optimizer in optimizers:
    optimizer.zero_grad(set_to_none=True)
  loss.backward()
  grad_norm = None
  if params is not None and max_norm is not None:
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
    if clip_value > 0:
      torch.nn.utils.clip_grad_value_(params, clip_value)
  for optimizer in optimizers:
    optimizer.step()
  return grad_norm


def graph_state(
  modules: Iterable[nn.Module], optimizers: Iterable[torch.optim.Optimizer]
) -> list[torch.Tensor]:
  state: list[torch.Tensor] = []
  for module in modules:
    state += [*module.parameters(), *module.buffers()]
  for optimizer in optimizers:
    state += [t for s in optimizer.state.values() for t in s.values()]
    state += [
      group["lr"] for group in optimizer.param_groups if torch.is_tensor(group["lr"])
    ]
  return state


def _identity(state: list[torch.Tensor]) -> list[int]:
  return [x.data_ptr() for x in state]


@functools.cache
def _capture_stream_and_pool(device: torch.device):
  return torch.cuda.Stream(device), torch.cuda.graph_pool_handle()


class CapturedUpdate:
  """CUDA-graph captured update on GPU; eager execution on CPU."""

  def __init__(
    self,
    fn: Callable[[TensorDict], dict[str, torch.Tensor]],
    state: Callable[[], list[torch.Tensor]],
    warmup: int = 3,
    enabled: bool = True,
  ):
    self._fn = fn
    self._state = state
    self._warmup = warmup
    self._enabled = enabled
    self._inputs: TensorDict | None = None
    self._graph: torch.cuda.CUDAGraph | None = None
    self._identity: list[int] = []
    self._outputs: dict[str, torch.Tensor] = {}

  def __call__(self, inputs: TensorDict) -> dict[str, torch.Tensor]:
    state = self._state()
    if not self._enabled or not state[0].is_cuda:
      return self._fn(inputs)
    with torch.cuda.device(state[0].device):
      stream, pool = _capture_stream_and_pool(state[0].device)
      if self._inputs is None:
        self._inputs = inputs.clone()
      else:
        self._inputs.update_(inputs)
      if self._warmup > 0:
        self._warmup -= 1
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
          outputs = self._fn(self._inputs)
        torch.cuda.current_stream().wait_stream(stream)
        return outputs
      if self._graph is None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
          self._outputs = self._fn(self._inputs)
        self._graph, self._identity = graph, _identity(self._state())
      elif _identity(state) != self._identity:
        raise RuntimeError("a captured tensor moved")
      self._graph.replay()
      torch.cuda.current_stream().synchronize()
      return self._outputs


# ---------------------------------------------------------------------------
# World Model Learner
# ---------------------------------------------------------------------------


@dataclass
class WorldModelLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 10
  batch_size: int = 1024
  horizon: int = 8
  muon_weight_decay: float = 0.1

  # Bryson's Rule nominal errors
  nominal_error_root_pose_pos: float = 0.01
  nominal_error_root_pose_ori: float = 0.02
  nominal_error_joint_pos: float = 0.1
  nominal_error_joint_vel: float = 3.14


class WorldModelLearner:
  """Supervised autoregressive trainer for the world model dynamics."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: GenCoordRepresentation,
    cfg: WorldModelLearnerCfg,
    device: str = "cpu",
    use_cuda_graphs: bool = True,
    mirror: Callable[[TensorDict], TensorDict] | None = None,
    mirror_share: float = 0.0,
  ) -> None:
    self.dynamics = dynamics
    self.representation = representation
    self._mirror, self._mirror_share = mirror, mirror_share
    self.cfg = cfg
    self.device = device
    is_cuda = torch.device(device).type == "cuda"

    self._all_params = list(dynamics.parameters())
    self.optimizers = build_optimizers(
      [dynamics], self.cfg.lr, device=self.device, muon_weight_decay=cfg.muon_weight_decay
    )
    self.loss_group_weights = {
      name: 1.0 / getattr(cfg, attr) ** 2
      for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
    }

    self._compiled_rollout = torch.compile(self._rollout) if is_cuda else self._rollout
    self._compiled_compute_losses = (
      torch.compile(self._compute_losses) if is_cuda else self._compute_losses
    )
    self._compiled_represent = (
      torch.compile(self.representation.represent)
      if is_cuda
      else self.representation.represent
    )
    self._captured_update = CapturedUpdate(
      self._update_from,
      lambda: graph_state([dynamics, representation], self.optimizers),
      enabled=use_cuda_graphs,
    )

  def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
    rep_states = self.representation.represent(states)
    rep_states_flat = rep_states.reshape(-1, rep_states.shape[-1])
    actions_flat = actions.reshape(-1, actions.shape[-1])

    normalizers = self.dynamics.normalizers()
    for n in normalizers:
      n.train()
    self.dynamics.state_normalizer.update(rep_states_flat)
    self.dynamics.action_normalizer.update(self.dynamics.proc(actions_flat))
    for n in normalizers:
      n.eval()

  def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.dynamics.train()
    for p in self._all_params:
      p.requires_grad_(True)
    batches = torch.stack([td.select("state", "action", "prev_action", "sim_ctx") for td in data])
    if self._mirror is not None:
      n = int(batches.shape[1] * self._mirror_share)
      batches[:, :n] = self._mirror(batches[:, :n])
    return self._captured_update(batches)

  def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
    stats = []
    for td in batches.unbind(0):
      full_states = td["state"]
      actions = td["action"]
      all_rep_states = self._compiled_represent(full_states)
      all_aux_states = self.representation.extract_aux_state(full_states)
      init_rep_state = all_rep_states[:, 0, :]
      init_aux = all_aux_states[:, 0, :]
      sim_ctx = td["sim_ctx"][:, 0]

      pred_rep_states, pred_aux_states = self._compiled_rollout(
        init_rep_state, actions, td["prev_action"][:, 0], init_aux, sim_ctx
      )
      loss_state, group_mse = self._compiled_compute_losses(
        pred_rep_states,
        pred_aux_states,
        all_rep_states[:, 1:],
        all_aux_states[:, 1:],
      )
      _optimize_step(self.optimizers, loss_state, self._all_params, max_norm=1.0)
      stats.append(torch.cat([loss_state.unsqueeze(0), group_mse]).detach())

    names = ["state", *self.loss_group_weights]
    means = torch.stack(stats).mean(0)
    return {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}

  def _rollout(
    self,
    init_rep_state: torch.Tensor,
    actions: torch.Tensor,
    init_prev_action: torch.Tensor,
    init_aux: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    rep_state, aux, prev_action = init_rep_state, init_aux, init_prev_action
    pred_rep_states: list[torch.Tensor] = []
    pred_aux_states: list[torch.Tensor] = []
    for k in range(actions.shape[1] - 1):
      aux, rep_state = self.dynamics(rep_state, actions[:, k], aux, sim_ctx, prev_action)
      prev_action = actions[:, k]
      pred_rep_states.append(rep_state)
      pred_aux_states.append(aux)
    return torch.stack(pred_rep_states, dim=1), torch.stack(pred_aux_states, dim=1)

  def _compute_losses(
    self,
    pred_rep_states: torch.Tensor,
    pred_aux_states: torch.Tensor,
    gt_rep_states: torch.Tensor,
    gt_aux_states: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    loss_blocks = self.representation.loss_blocks
    pred_blocks = loss_blocks(pred_rep_states, pred_aux_states)
    gt_blocks = loss_blocks(gt_rep_states, gt_aux_states)
    sq_errs = {name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks}
    group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
    widths = torch.stack(
      [group_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()]
    )
    weights = torch.stack(
      [group_mse.new_full((), self.loss_group_weights[name]) for name in sq_errs]
    )
    loss_state = (group_mse * weights * widths).sum() / widths.sum()
    return loss_state, group_mse


# ---------------------------------------------------------------------------
# Policy Learners (BPTT and Actor-Critic BPTT)
# ---------------------------------------------------------------------------


@dataclass
class BpttPolicyLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 1
  batch_size: int = 2048
  horizon: int = 16
  gamma: float = 1.0
  survival_masking: bool = True
  beta2: float = 0.95
  grad_clip_value: float = 0.1
  muon_weight_decay: float = 0.1


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
  gamma: float = 0.99
  lam: float = 0.95


def gae_returns(
  values: torch.Tensor,
  last_value: torch.Tensor,
  rewards: torch.Tensor,
  dones: torch.Tensor,
  gamma: float,
  lam: float,
) -> torch.Tensor:
  """GAE returns ``A_t + V(s_t)`` over a time-major imagined rollout."""
  returns = torch.empty_like(values)
  advantage = 0.0
  next_value = last_value
  for t in reversed(range(values.shape[0])):
    not_done = 1.0 - dones[t]
    delta = rewards[t] + not_done * gamma * next_value - values[t]
    advantage = delta + not_done * gamma * lam * advantage
    returns[t] = advantage + values[t]
    next_value = values[t]
  return returns


class BpttPolicyLearner:
  """Direct BPTT policy learner through the differentiable world model."""

  def __init__(
    self,
    policy: nn.Module,
    wm_env: WorldModelEnv,
    cfg: BpttPolicyLearnerCfg,
    device: str = "cpu",
    use_cuda_graphs: bool = True,
  ):
    self.actor = policy
    self.wm_env = wm_env
    self.cfg = cfg
    self.actor_params = list(self.actor.parameters())
    self.actor_optimizers = build_optimizers(
      [self.actor],
      self.cfg.lr,
      betas=(0.9, self.cfg.beta2),
      device=device,
      muon_weight_decay=self.cfg.muon_weight_decay,
    )
    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )
    self._captured_update = CapturedUpdate(
      self._update_from, self._graph_state, enabled=use_cuda_graphs
    )

  def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.actor.train()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    return self._captured_update(torch.stack(list(starts)))

  def _update_from(self, starts: TensorDict) -> dict[str, torch.Tensor]:
    totals: dict[str, torch.Tensor] = {}
    for start in starts.unbind(0):
      for k, v in self._train_batch(start).items():
        totals[k] = totals[k] + v if k in totals else v
    n = starts.shape[0]
    reward = totals.pop("return") / self.cfg.horizon / n / self.wm_env.representation.dt
    return {"Policy/reward": reward} | {f"Policy/{k}": v / n for k, v in totals.items()}

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    cfg = self.cfg
    obs = self.wm_env.reset(start)
    is_cuda = obs.device is not None and obs.device.type == "cuda"
    ret, aux_loss, survival = 0.0, 0.0, 1.0
    rollout: list[TensorDict] = []
    term_prob = torch.zeros(start.shape[0], device=start.device)
    for t in range(cfg.horizon):
      with torch.autocast("cuda", torch.bfloat16, enabled=is_cuda):
        actions = self._rollout_actor(obs).float()
      next_obs, reward, term_prob = self.wm_env.step(actions)
      step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      ret = ret + cfg.gamma**t * survival * reward
      aux_loss = aux_loss + getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
      if cfg.survival_masking:
        survival = survival * (1 - term_prob)
      obs = next_obs
    ret = ret + self._bootstrap(obs, survival, term_prob)
    loss = (-ret + aux_loss).mean()
    grad_norm = _optimize_step(
      self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value
    )
    out: dict[str, torch.Tensor] = {"return": ret.mean().detach()}
    if grad_norm is not None:
      out["grad_norm"] = grad_norm.detach()
    out.update(self._fit_critic(rollout, obs))
    out.update(getattr(self.actor, "auxiliary_stats", lambda: {})())
    return out

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor | float:
    del obs, survival, term_prob
    return 0.0

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    del rollout, last_obs
    return {}

  def _graph_state(self) -> list[torch.Tensor]:
    wm = self.wm_env
    modules = [self.actor, wm.dynamics, wm.representation]
    return graph_state(modules, self.actor_optimizers)


class ActorCriticPolicyLearner(BpttPolicyLearner):
  """BPTT policy learner with critic bootstrapping and GAE value fitting."""

  def __init__(
    self,
    policy: nn.Module,
    critic: nn.Module,
    wm_env: WorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    device: str = "cpu",
    use_cuda_graphs: bool = True,
  ):
    super().__init__(policy, wm_env, cfg, device, use_cuda_graphs=use_cuda_graphs)
    self.critic = critic
    self.critic_optimizers = build_optimizers(
      [critic], self.cfg.lr, device=device, muon_weight_decay=self.cfg.muon_weight_decay
    )
    self._v_max = self.wm_env.max_step_reward / (1 - self.cfg.gamma)

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor:
    self.critic.requires_grad_(False)
    value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
    alive = survival if self.cfg.survival_masking else 1.0 - term_prob
    return self.cfg.gamma**self.cfg.horizon * value * alive

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    steps = torch.stack(rollout)
    with torch.no_grad():
      values = self.critic(steps["critic"])
      last_value = self.critic(last_obs["critic"])
    returns = gae_returns(
      values,
      last_value,
      steps["reward"].unsqueeze(-1),
      steps["done"].unsqueeze(-1),
      self.cfg.gamma,
      self.cfg.lam,
    ).clamp(max=self._v_max)
    obs, returns = steps["critic"].flatten(0, 1), returns.flatten(0, 1)
    n_usable = (len(returns) // 4) * 4
    if n_usable == 0:
      return {}
    perm = torch.randperm(n_usable, device=returns.device)
    self.critic.requires_grad_(True)
    losses = []
    for _ in range(5):
      for idx in perm.view(4, -1):
        loss = (returns[idx] - self.critic(obs[idx])).pow(2).mean()
        _optimize_step(
          self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0
        )
        losses.append(loss.detach())
    return {"value_function": torch.stack(losses).mean()}

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + graph_state([self.critic], self.critic_optimizers)
