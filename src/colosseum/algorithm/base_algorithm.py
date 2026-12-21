"""Base algorithm class with checkpoint utilities.

Inspired by holosoma's BaseAlgo pattern, providing minimal save/load functionality
for RL algorithms.
"""

from __future__ import annotations

import os
import re
import time
import zipfile
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Union

import numpy as np
import torch
from loguru import logger
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils import spaces as mjlab_spaces

from colosseum.algorithm.normalization import ObsNormalizer
from colosseum.utils.logger import log_training_step

if TYPE_CHECKING:
  from colosseum.config.types.algorithm import AlgorithmConfig

# Type alias for observation structure from mjlab environments
ObsType = Union[dict[str, Union[torch.Tensor, dict[str, torch.Tensor]]], torch.Tensor]


def cpu_state(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
  """Move all tensors in state dict to CPU.

  Args:
      state_dict: State dictionary with tensors

  Returns:
      State dictionary with all tensors on CPU
  """
  return {
    k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()
  }


class BaseAlgorithm(ABC):
  """Base class for RL algorithms with checkpoint functionality.

  Provides:
  - Abstract train() method that subclasses must implement
  - save() and load() interface for checkpointing
  - Metadata management for reproducibility
  - Clean checkpoint structure
  - Optional logging callback

  Subclasses must implement:
  - train() method (main training loop)
  - save() method (checkpoint saving)
  - load() method (checkpoint loading)

  Args:
      config: Algorithm configuration
      env: Environment instance
      device: Torch device for training (e.g., "cuda", "cpu")
      log_fn: Optional logging callback (metrics_dict, step) -> None
      log_interval: Logging cadence in environment steps
  """

  # Set by train.py once the run's manifest is written: each checkpoint then
  # gets its ONNX alongside (see _export_onnx).
  export_onnx_on_save = False

  def __init__(
    self,
    config: "AlgorithmConfig",
    env: ManagerBasedRlEnv,
    device: str | torch.device,
    log_fn: Callable[[dict[str, float], int], None],
    log_interval: int,
  ) -> None:
    self.config = config
    self.device = torch.device(device) if isinstance(device, str) else device
    self.log_fn = log_fn
    self.log_interval = int(log_interval)
    self._metadata: dict[str, Any] = {}
    self.seed = config.seed
    self.actor: Any  # Set by subclasses (e.g., PPO._build_networks)
    self.actor_obs_normalizer: ObsNormalizer  # Set by subclasses
    self.critic_obs_normalizer: ObsNormalizer  # Set by subclasses

    # Instantiate environment using provided class
    self.env = env
    # Check if using Dict observations (mjlab-style)
    self.use_dict_obs = isinstance(self.env.single_observation_space, mjlab_spaces.Dict)

    # Episode tracking (universal for all episodic RL algorithms)
    self.latest_episode_metrics: dict[str, float] | None = None
    self.episode_lengths: deque[float] = deque(maxlen=100)  # Rolling average buffer
    self.start_time: float | None = None

    # Success rate tracking: rolling window over last 100 finished episodes
    # Each entry is True (success) or False (failure/timeout)
    self.episode_outcomes: deque[bool] = deque(maxlen=100)

    # Optional checkpointing configuration (set by runner)
    self._checkpoint_dir: Path | None = None
    self._save_interval: int | None = None
    self._keep_last_n: int = 2
    self._milestone_interval: int = 200_000_000
    self._last_save_step: int = -1
    self._on_checkpoint_saved: Callable[[Path, int], None] | None = None

    # Global step counter (total env transitions across the full training run)
    self.global_step: int = 0

    # Distributed training state (set by torchrun process env).
    self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    self.rank = int(os.environ.get("RANK", "0"))
    self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    self.is_distributed = (
      self.world_size > 1
      and torch.distributed.is_available()
      and torch.distributed.is_initialized()
    )
    self.is_main_process = self.rank == 0

    # Setting the seed
    self._maybe_seed()

  def get_actor_obs(self, obs: ObsType) -> torch.Tensor:
    """Extract actor observations from obs dict (rsl_rl style).

    Args:
        obs: Either a dict with "actor" key or a flat tensor

    Returns:
        Tensor of shape (num_envs, actor_obs_dim)
    """
    if self.use_dict_obs:
      assert isinstance(obs, dict), "Expected dict observations but got tensor"
      policy_obs = obs["actor"]
      assert isinstance(policy_obs, torch.Tensor), "Expected actor obs to be a tensor"
      return policy_obs
    assert isinstance(obs, torch.Tensor), "Expected tensor observations but got dict"
    return obs

  def get_critic_obs(self, obs: ObsType) -> torch.Tensor:
    """Extract critic observations from obs dict (rsl_rl style).

    Args:
        obs: Either a dict with "critic" key or a flat tensor

    Returns:
        Tensor of shape (num_envs, critic_obs_dim)
    """
    if self.use_dict_obs:
      assert isinstance(obs, dict), "Expected dict observations but got tensor"
      critic_obs = obs["critic"]
      assert isinstance(critic_obs, torch.Tensor), "Expected critic obs to be a tensor"
      return critic_obs
    assert isinstance(obs, torch.Tensor), "Expected tensor observations but got dict"
    return obs

  def _unwrap_env(self):
    """Get underlying environment (handles wrappers)."""
    return getattr(self, "unwrapped_env", self.env)

  def update_episode_counts(
    self,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    success_term_name: str = "arrived_at_goal",
  ) -> None:
    """Update rolling success rate for episodes that ended this step.

    For each finished episode, appends True (success) or False (failure/timeout)
    to a rolling deque of the last 100 episodes.

    Success is determined by checking whether the specific termination term
    (e.g., "arrived_at_goal") fired, rather than treating all non-timeout
    terminations as success.

    Args:
        terminated: Boolean tensor (num_envs,) - True if episode terminated
        truncated: Boolean tensor (num_envs,) - True if episode timed out
        success_term_name: Name of the termination term that indicates success

    Example:
        >>> obs, rewards, terminated, truncated, infos = self.env.step(actions)
        >>> self.update_episode_counts(terminated, truncated)
    """
    dones = terminated | truncated
    num_done = dones.sum().item()
    if num_done == 0:
      return

    # Check if the success termination term exists and fired
    unwrapped = getattr(self.env, "unwrapped", self.env)
    term_mgr = getattr(unwrapped, "termination_manager", None)
    if term_mgr is not None and success_term_name in term_mgr.active_terms:
      success_flags = term_mgr.get_term(success_term_name)  # [num_envs] bool
    else:
      # Fallback: any non-timeout termination counts as success
      success_flags = terminated & ~truncated

    # Append one outcome per finished episode
    done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
    for idx in done_indices:
      self.episode_outcomes.append(bool(success_flags[idx].item()))

  def _log_training_metrics(
    self,
    step: int,
    losses_buffer: dict[str, list[float]],
    collection_time: float,
    learning_time: float,
    log_interval: int,
    total_timesteps: int,
    title: str = "Training",
    use_rich: bool = True,
    steps_per_log_step: int = 1,
  ) -> None:
    """Log comprehensive training metrics to W&B and Rich panel.

    Generic implementation that works for all algorithms.
    Algorithms are responsible for:
    - Accumulating losses in losses_buffer
    - Updating self.latest_episode_metrics from env infos
    - Updating self.episode_lengths when episodes complete

    Args:
        step: Current training step
        losses_buffer: Accumulated losses over log_interval
        collection_time: Total collection phase time (seconds)
        learning_time: Total learning phase time (seconds)
        log_interval: Number of steps between logs
        total_timesteps: Total training steps
        title: Title for console output (e.g., "SAC Training")
        use_rich: Whether to use Rich console output
        steps_per_log_step: Env steps per log step (1 for SAC, num_steps_per_env for PPO)
    """
    # Only rank 0 emits logs/metrics in distributed mode.
    if not self.is_main_process:
      return

    # Average accumulated losses
    avg_losses: dict[str, float] = {
      k: float(np.mean(v)) for k, v in losses_buffer.items() if len(v) > 0
    }

    # Time metrics
    assert self.start_time is not None, "start_time must be set before logging"

    # Total elapsed time since training started
    elapsed_time = time.time() - self.start_time

    # Steps per second (overall average)
    sps = int(step / elapsed_time) if elapsed_time > 0 else 0

    # Interval metrics (for this logging period)
    interval_time = collection_time + learning_time
    fps = (
      (self.env.num_envs * log_interval * steps_per_log_step) / interval_time
      if interval_time > 0
      else 0.0
    )

    # Prepare episode metrics for display
    episode_metrics_for_display = None
    curriculum_step = int(self.env.unwrapped.common_step_counter)
    if self.latest_episode_metrics is not None:
      episode_metrics_for_display = self.latest_episode_metrics.copy()

      # Mean/Reward: prefer rolling average from algorithm (e.g. PPO's rewbuffer)
      # if the algorithm already added it to losses_buffer; otherwise fall back
      # to the snapshot sum of per-step reward components from infos["log"].
      if "mean_reward" in avg_losses:
        episode_metrics_for_display["Mean/Reward"] = avg_losses["mean_reward"]
      else:
        episode_metrics_for_display["Mean/Reward"] = sum(
          v
          for k, v in self.latest_episode_metrics.items()
          if k.startswith("Episode_Reward/")
        )

      # Add mean episode length from tracked completed episodes
      if len(self.episode_lengths) > 0:
        episode_metrics_for_display["Mean/Episode_Length"] = float(
          np.mean(self.episode_lengths)
        )

    # Logging architecture:
    # - log_fn: Logs to W&B (train/ and episode metrics with their original prefixes)
    # - log_training_step: Rich console output only (no W&B to avoid duplication)
    assert self.log_fn is not None, "log_fn must be provided for logging"

    # Log training metrics to W&B
    train_metrics = {f"train/{k}": v for k, v in avg_losses.items()}
    train_metrics["time/interval_collection"] = (
      collection_time  # Time for this interval
    )
    train_metrics["time/interval_learning"] = learning_time  # Time for this interval
    train_metrics["time/interval_total"] = interval_time  # Time for this interval
    train_metrics["time/elapsed"] = elapsed_time  # Total time since start
    train_metrics["time/sps"] = sps  # Overall steps/sec
    train_metrics["time/fps"] = fps  # Interval frames/sec
    self.log_fn(train_metrics, step)

    # Log episode metrics to W&B
    if self.latest_episode_metrics is not None:
      self.log_fn(self.latest_episode_metrics, step)
    if episode_metrics_for_display is not None:
      self.log_fn(episode_metrics_for_display, step)

    # Log rolling success rate (last 100 episodes)
    if len(self.episode_outcomes) > 0:
      success_rate = sum(self.episode_outcomes) / len(self.episode_outcomes)
      self.log_fn(
        {
          "Episode_Success/rate": success_rate,
        },
        step,
      )

    # Console output (Rich or loguru) - no W&B logging
    log_training_step(
      step=step,
      total_steps=total_timesteps,
      loss_dict=avg_losses,
      episode_metrics=episode_metrics_for_display,
      curriculum_step=curriculum_step,
      collection_time=collection_time,
      learning_time=learning_time,
      elapsed_time=elapsed_time,
      num_envs=self.env.num_envs,
      log_interval=log_interval,
      title=title,
      use_rich=self.config.use_rich_logging,
      steps_per_log_step=steps_per_log_step,
    )

  @abstractmethod
  def train(self) -> None:
    """Main training loop."""
    pass

  def attach_metadata(self, **kwargs: Any) -> None:
    """Attach metadata that will be saved with checkpoints."""
    self._metadata.update(kwargs)

  def _maybe_seed(self) -> None:
    if self.seed is None:
      return
    np.random.seed(self.seed)
    torch.manual_seed(self.seed)
    torch.backends.cudnn.deterministic = True

  # --- Checkpointing helpers configured by the training driver ---
  def configure_checkpointing(
    self,
    checkpoint_dir: str | Path,
    save_interval: int | None,
    keep_last_n: int = 2,
    milestone_interval: int = 200_000_000,
    on_checkpoint_saved: Callable[[Path, int], None] | None = None,
  ) -> None:
    """Enable periodic checkpoint saving during training."""
    self._checkpoint_dir = Path(checkpoint_dir)
    if save_interval is None or save_interval <= 0:
      self._save_interval = None
    else:
      self._save_interval = int(save_interval)
    self._keep_last_n = int(keep_last_n)
    self._milestone_interval = int(milestone_interval)
    self._last_save_step = 0
    self._on_checkpoint_saved = on_checkpoint_saved

  def _maybe_save_checkpoint(self, step: int) -> None:
    """Save a periodic checkpoint when due."""
    if self._checkpoint_dir is None:
      return

    if self._save_interval is None or self._save_interval <= 0:
      return

    due = (step - self._last_save_step) >= self._save_interval
    if not due:
      return

    ckpt_dir = self._checkpoint_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / f"model_{step:07d}.pt"
    try:
      self.save(ckpt_path, global_step=step)
      self._last_save_step = step

      # Maintain a 'latest.pt' symlink for easy discovery
      latest_link = ckpt_dir / "latest.pt"
      try:
        if latest_link.exists() or latest_link.is_symlink():
          latest_link.unlink()
        latest_link.symlink_to(ckpt_path.name)
      except Exception:
        # Fallback: copy if symlink not permitted
        try:
          import shutil

          shutil.copy2(ckpt_path, latest_link)
        except Exception:
          pass

      # Prune only after the new checkpoint is safely on disk, so a failed save
      # can never cost us a known-good one.
      self._prune_checkpoints(ckpt_dir)
      if self._on_checkpoint_saved is not None:
        self._on_checkpoint_saved(ckpt_path, step)

    except Exception as e:
      logger.error(f"Failed to save checkpoint at step {step}: {e}")

  def _prune_checkpoints(self, ckpt_dir: Path) -> None:
    """Delete periodic checkpoints outside the retention policy.

    Keeps the most recent ``keep_last_n`` checkpoints plus the earliest
    checkpoint in each ``milestone_interval`` window. Selection is derived
    purely from the filenames on disk, so it stays correct across resumes.
    """
    if self._keep_last_n <= 0 and self._milestone_interval <= 0:
      return

    entries: list[tuple[int, Path]] = []
    for path in ckpt_dir.glob("model_*.pt"):
      if path.is_symlink():
        continue
      match = re.match(r"model_(\d+)", path.name)
      if match is not None:
        entries.append((int(match.group(1)), path))
    entries.sort()

    keep: set[Path] = set()
    if self._keep_last_n > 0:
      keep.update(path for _, path in entries[-self._keep_last_n :])
    if self._milestone_interval > 0:
      milestones: dict[int, Path] = {}
      for step, path in entries:
        milestones.setdefault(step // self._milestone_interval, path)
      keep.update(milestones.values())

    for _, path in entries:
      if path not in keep:
        try:
          path.unlink()
          path.with_suffix(".onnx").unlink(missing_ok=True)
        except OSError as e:
          logger.warning(f"Could not prune checkpoint {path.name}: {e}")

  def _eval_get_action(self, normalized_obs: torch.Tensor) -> torch.Tensor:
    """Deterministic action for evaluation."""
    raise NotImplementedError

  def _restore_env_step_counter(self) -> None:
    """Restore env.common_step_counter from global_step after loading a checkpoint.

    common_step_counter increments once per env.step() call (i.e. once per
    policy step across all parallel envs), so it equals global_step / num_envs.
    Without this, curriculum stages restart from 0 on every resume.
    """
    common_step = self.global_step // self.env.num_envs
    self.env.unwrapped.common_step_counter = common_step
    logger.info(
      f"Restored common_step_counter={common_step} from global_step={self.global_step}"
    )

  @abstractmethod
  def save(self, path: str | Path, **extra_state: Any) -> None:
    """Save checkpoint to disk."""
    pass

  @abstractmethod
  def load(self, path: str | Path) -> dict[str, Any]:
    """Load checkpoint from disk."""
    pass

  def _save_checkpoint(
    self,
    path: str | Path,
    state_dict: dict[str, Any],
  ) -> None:
    """Internal helper to save checkpoint with metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if self._metadata:
      state_dict["metadata"] = self._metadata

    algo_name = getattr(self, "_algo_name", None)
    if algo_name is not None:
      state_dict.setdefault("algo_name", algo_name)

    # Persist any command-term state (e.g. a performance-gated curriculum grid).
    # Generic: the command manager decides what, if anything, to serialize.
    command_manager = getattr(self.env.unwrapped, "command_manager", None)
    if command_manager is not None:
      command_state = command_manager.state_dict()
      if command_state:
        state_dict.setdefault("command_manager", command_state)

    # Same for curriculum terms. A performance-gated stage lives on the term,
    # not in the step counter that _restore_env_step_counter rebuilds, so
    # without this every resume dropped it back to stage 0.
    curriculum_state = _curriculum_state_dict(
      getattr(self.env.unwrapped, "curriculum_manager", None)
    )
    if curriculum_state:
      state_dict.setdefault("curriculum_manager", curriculum_state)

    cpu_dict = {}
    for key, value in state_dict.items():
      if isinstance(value, dict):
        cpu_dict[key] = (
          cpu_state(value)
          if any(isinstance(v, torch.Tensor) for v in value.values())
          else value
        )
      elif isinstance(value, torch.Tensor):
        cpu_dict[key] = value.cpu()
      else:
        cpu_dict[key] = value

    # Write to a temporary file and rename into place. os.replace is atomic on
    # POSIX, so an interrupted or out-of-space write can never leave a truncated
    # file at the real checkpoint path.
    tmp_path = path.with_name(path.name + ".tmp")
    try:
      torch.save(cpu_dict, tmp_path)
      # Force the data out to disk so ENOSPC surfaces here, not silently later.
      with open(tmp_path, "rb+") as f:
        os.fsync(f.fileno())
      if not zipfile.is_zipfile(tmp_path):
        raise OSError(f"Checkpoint {tmp_path.name} is not a valid archive")
      os.replace(tmp_path, path)
    except BaseException:
      tmp_path.unlink(missing_ok=True)
      raise
    logger.success(f"Checkpoint saved: {path}")
    if self.export_onnx_on_save:
      self._export_onnx(path.with_suffix(".onnx"))

  def _export_onnx(self, path: Path) -> None:
    """The deployable graph of the weights just saved, from the code that
    trained them. A failure stops training; the .pt is already on disk."""
    # Deferred: export construction uses the concrete algorithm classes.
    from colosseum.tasks.tracking.export import embedded_export
    from colosseum.utils.manifest import verify_onnx_export
    from colosseum.utils.policy import build_export, export_onnx

    try:
      # Tracking policies ship with their clips inside the graph.
      policy = embedded_export(build_export(self), self.env)
      verify_onnx_export(policy, export_onnx(policy, path))
    except Exception:
      path.unlink(missing_ok=True)  # never leave an unverified graph to ship
      raise

  def _distributed_average_optimizer_grads(
    self, optimizer: torch.optim.Optimizer
  ) -> None:
    """Average gradients across all distributed workers.

    Concatenates all gradient tensors into a single flat tensor for a single
    all_reduce call (holosoma-style), which is significantly faster than issuing
    one collective per parameter.
    """
    if not self.is_distributed:
      return

    grad_views: list[torch.Tensor] = []
    seen: set[int] = set()
    for group in optimizer.param_groups:
      for param in group["params"]:
        if param is None or param.grad is None:
          continue
        param_id = id(param)
        if param_id in seen:
          continue
        seen.add(param_id)
        grad_views.append(param.grad.view(-1))

    if not grad_views:
      return

    all_grads = torch.cat(grad_views)
    torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
    all_grads.div_(self.world_size)

    offset = 0
    for grad_view in grad_views:
      numel = grad_view.numel()
      grad_view.copy_(all_grads[offset : offset + numel].view_as(grad_view))
      offset += numel

  def _synchronize_model_weights(
    self, *modules: torch.nn.Module
  ) -> None:
    """Broadcast model parameters from rank 0 to all workers after init.

    Without this, random initialization produces different starting weights on
    each GPU, which corrupts training from the first gradient step.
    """
    if not self.is_distributed:
      return

    for module in modules:
      for param in module.parameters():
        torch.distributed.broadcast(param.data, src=0)

    logger.info(f"Synchronized model weights across {self.world_size} GPUs")

  def _normalize_advantages_multi_gpu(
    self, advantages: torch.Tensor
  ) -> torch.Tensor:
    """Normalize advantages using global statistics across all GPUs.

    Standard local per-buffer normalization gives each GPU slightly different
    advantage scales. This computes the global mean and variance so all workers
    see identical advantages.
    """
    if not self.is_distributed:
      return (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    local_stats = torch.stack(
      [advantages.mean(), (advantages**2).mean()]
    )
    torch.distributed.all_reduce(local_stats, op=torch.distributed.ReduceOp.SUM)
    global_mean = local_stats[0] / self.world_size
    global_sq_mean = local_stats[1] / self.world_size
    global_std = torch.sqrt(global_sq_mean - global_mean**2 + 1e-8)

    return (advantages - global_mean) / global_std

  def _distributed_mean_scalar(self, value: float) -> float:
    """Compute cross-rank mean for a scalar float."""
    if not self.is_distributed:
      return value

    tensor = torch.tensor(value, device=self.device, dtype=torch.float32)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    tensor /= self.world_size
    return float(tensor.item())

  def _distributed_sum_vector(self, values: list[float]) -> list[float]:
    """Compute cross-rank sum for a small float vector."""
    if not self.is_distributed:
      return values

    tensor = torch.tensor(values, device=self.device, dtype=torch.float64)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return [float(v) for v in tensor.tolist()]

  def _load_checkpoint(
    self,
    path: str | Path,
    map_location: str | torch.device | None = None,
  ) -> dict[str, Any]:
    """Internal helper to load checkpoint."""
    path = Path(path)

    if not path.exists():
      raise FileNotFoundError(f"Checkpoint not found: {path}")

    if map_location is None:
      map_location = self.device

    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    logger.success(f"Checkpoint loaded: {path}")

    command_state = checkpoint.get("command_manager")
    if command_state:
      command_manager = getattr(self.env.unwrapped, "command_manager", None)
      if command_manager is not None:
        command_manager.load_state_dict(command_state)

    curriculum_state = checkpoint.get("curriculum_manager")
    if curriculum_state:
      _curriculum_load_state_dict(
        getattr(self.env.unwrapped, "curriculum_manager", None), curriculum_state
      )

    return checkpoint


def _curriculum_terms(manager: Any) -> list[tuple[str, Any]]:
  """(name, term) pairs of a CurriculumManager; empty for a Null manager."""
  names = getattr(manager, "_term_names", None)
  cfgs = getattr(manager, "_term_cfgs", None)
  if not names or not cfgs:
    return []
  return [(name, cfg.func) for name, cfg in zip(names, cfgs, strict=False)]


def _curriculum_state_dict(manager: Any) -> dict[str, dict[str, Any]]:
  """Per-term state from class-based curriculum terms that define state_dict().

  Mirrors CommandManager.state_dict: only terms that return something are
  included, keyed by term name, so stateless terms cost nothing.
  """
  out: dict[str, dict[str, Any]] = {}
  for name, term in _curriculum_terms(manager):
    fn = getattr(term, "state_dict", None)
    if callable(fn):
      term_state = fn()
      if term_state:
        out[name] = term_state
  return out


def _curriculum_load_state_dict(manager: Any, state: dict[str, dict[str, Any]]) -> None:
  """Restore per-term state by name; entries for unknown terms are ignored."""
  for name, term in _curriculum_terms(manager):
    fn = getattr(term, "load_state_dict", None)
    if name in state and callable(fn):
      fn(state[name])
