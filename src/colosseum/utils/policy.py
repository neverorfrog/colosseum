"""Policy loading and ONNX export under the deployment contract.

The graph takes ONE float32 input ``obs`` shaped [1, frames, frame_dim]: the
history of one named frame, oldest first. It returns ``actions``.

Every network in the graph reads that history through a HistoryReader: its
group's terms, its newest frames, reordered into the term-major layout mjlab
trained on. The graph holds deep copies of the inference modules, so the
training modules are never moved or switched to eval (``frozen_copy``).
"""

from __future__ import annotations

import importlib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from loguru import logger
from torch import nn

from colosseum.utils.observation_layout import (
  HistoryLayout,
  frame_of,
  term_frames_of,
)

if TYPE_CHECKING:
  from colosseum.algorithm.ppo import PPO


def load_policy(task, env, device, checkpoint: str):
  # A task that runs a foreign policy loads it itself.
  if hasattr(task, "load_policy"):
    return task.load_policy(checkpoint, env, device)
  algo_cfg = task.algo_cfg
  module_path, class_name = algo_cfg.target.rsplit(":", 1)
  algo_cls = getattr(importlib.import_module(module_path), class_name)

  def build(cfg):
    return algo_cls(
      config=cfg, env=env, device=device, log_fn=lambda *_: None, log_interval=-1
    )

  algo = build(algo_cfg)
  algo.load(checkpoint, inference_only=True)
  algo.actor.eval()
  algo.actor_obs_normalizer.eval()

  def policy(obs):
    with torch.no_grad():
      x = algo.actor_obs_normalizer(algo.get_actor_obs(obs))
      return algo._eval_get_action(x)

  return policy


@dataclass
class PolicyExport:
  model: nn.Module
  layout: HistoryLayout
  output_names: tuple[str, ...] = ("actions",)
  traced: bool = False


def frozen_copy(module: nn.Module) -> nn.Module:
  """deepcopy, keeping out the outputs a training forward pass leaves cached on
  a module (goals_, prior_mean_, the last ``distribution``): they carry
  autograd history, which deepcopy refuses, and every call recomputes them."""
  memo = {}
  for m in module.modules():
    for v in vars(m).values():
      for t in v.values() if isinstance(v, dict) else (v,):
        if isinstance(t, torch.distributions.Distribution):
          memo[id(t)] = None
        elif isinstance(t, torch.Tensor) and t.grad_fn is not None:
          memo[id(t)] = t.detach()
  return deepcopy(module, memo)


class HistoryReader(nn.Module):
  """A group's terms and newest `frames` frames, read out of the shared history.

  Term-major, as an mjlab group trains on.
  """

  def __init__(
    self,
    layout: HistoryLayout,
    terms,
    frames: int,
    term_frames: list[int] | None = None,
  ):
    super().__init__()
    if not 0 < frames <= layout.frames:
      raise ValueError(
        f"reader wants {frames} frames, the history holds {layout.frames}"
      )
    if term_frames is not None:
      if len(term_frames) != len(terms):
        raise ValueError(
          f"term_frames length {len(term_frames)} != terms length {len(terms)}"
        )
      if any(not 0 < f <= layout.frames for f in term_frames):
        raise ValueError(
          f"term_frames {term_frames} out of range for layout.frames={layout.frames}"
        )
    columns, start = {}, 0
    for name, dim in layout.terms:
      columns[name] = range(start, start + dim)
      start += dim
    self.register_buffer(
      "columns",
      torch.tensor([i for name, _ in terms for i in columns[name]], dtype=torch.long),
    )
    self.frames = frames
    self.dims = [dim for _, dim in terms]
    self.term_frames = (
      list(term_frames) if term_frames is not None else [frames] * len(terms)
    )

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    selected = history[:, -self.frames :, self.columns]
    # mjlab concatenates each term's own history window (oldest first), then the next term.
    return torch.cat(
      [
        t[:, -h:, :].flatten(1)
        for t, h in zip(selected.split(self.dims, dim=-1), self.term_frames)
      ],
      dim=-1,
    )


# --------------------------------------------------------------------------- #
# PPO
# --------------------------------------------------------------------------- #


def ppo_layout(algo: PPO) -> HistoryLayout:
  """The actor's frame over its history."""
  return HistoryLayout(*frame_of(algo.env.observation_manager, "actor"))


class PpoInference(nn.Module):
  def __init__(self, algo: PPO, layout: HistoryLayout):
    super().__init__()
    om = algo.env.observation_manager
    self.actor_reader = HistoryReader(
      layout, *frame_of(om, "actor"), term_frames=term_frames_of(om, "actor")
    )
    self.actor_norm = frozen_copy(algo.actor_obs_normalizer)
    self.actor = frozen_copy(algo.actor)
    self.cpu().eval()

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    return self.actor.act_inference(self.actor_norm(self.actor_reader(history)))


# --------------------------------------------------------------------------- #
# SuperMimic
# --------------------------------------------------------------------------- #


def supermimic_layout(algo) -> HistoryLayout:
  """The actor's proprio frame over its history, plus t2-tracking's two goal terms,
  which carry the same numbers as SuperMimic's actor goal."""
  from colosseum.algorithm.supermimic.representations import GOAL_REL_ORI_DIM

  terms, _ = frame_of(algo.env.observation_manager, "actor")
  goal_dim = next(ts for ts in algo.actor.task_specs if ts.name == "motion").goal_dim
  goal = [
    ("motion_command_window", goal_dim - GOAL_REL_ORI_DIM),
    ("motion_anchor_ori_window_b", GOAL_REL_ORI_DIM),
  ]
  return HistoryLayout(terms + goal, algo.actor.history_length)


class SuperMimicInference(nn.Module):
  """SuperMimic's actor: proprio history (frame-major, as it trains), goal from the
  newest frame."""

  def __init__(self, algo, layout: HistoryLayout):
    super().__init__()
    self.goal_dim = sum(d for n, d in layout.terms[-2:])
    self.actor = frozen_copy(algo.deploy_actor)
    self.cpu().eval()

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    proprio = history[..., : -self.goal_dim]
    return self.actor.act_motion(proprio, history[:, -1, -self.goal_dim :])


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #


def build_export(algo: PPO) -> PolicyExport:
  from colosseum.algorithm.supermimic.algorithm import SuperMimic

  if isinstance(algo, SuperMimic):
    layout = supermimic_layout(algo)
    return PolicyExport(SuperMimicInference(algo, layout), layout, traced=True)
  layout = ppo_layout(algo)
  return PolicyExport(PpoInference(algo, layout), layout)


def export_onnx(policy: PolicyExport, path: str | Path) -> Path:
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  dummy = torch.zeros(policy.layout.shape)
  model = policy.model
  if policy.traced:
    with torch.no_grad():
      model = torch.jit.trace(model, dummy)
  torch.onnx.export(
    model,
    (dummy,),
    str(path),
    export_params=True,
    opset_version=18,
    input_names=["obs"],
    output_names=list(policy.output_names),
    external_data=False,  # weights inside the single .onnx
    dynamo=not policy.traced,
  )
  logger.success(f"ONNX exported: {path}")
  return path


__all__ = ["load_policy", "PolicyExport", "build_export", "export_onnx"]
