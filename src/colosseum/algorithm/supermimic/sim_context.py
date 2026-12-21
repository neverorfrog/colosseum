# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""Per-env sim-context conditioning for the SuperMimic world model."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEGENERATE_HALF_WIDTH = 1e-3
_ENTITY_IDS_ATTR = {"body": "body_ids", "site": "site_ids", "geom": "geom_ids"}


def _mean_scale(lo: float, hi: float) -> tuple[float, float]:
  """Range -> ``(mean, scale)``, clamping degenerate half-widths to 1.0."""
  assert hi >= lo, f"empty range: lo={lo}, hi={hi}"
  half = (hi - lo) / 2.0
  return (lo + hi) / 2.0, half if half > _DEGENERATE_HALF_WIDTH else 1.0


class SimContextSpec(ABC):
  name: str
  dim: int

  @abstractmethod
  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    """Resolve indices and ``dim``; return each column's DR range ``(lo, hi)``."""
    ...

  @abstractmethod
  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return raw per-env values of shape ``(num_envs, dim)``."""
    ...

  def mirror(self, raw: torch.Tensor, mirror_joints) -> torch.Tensor:
    """Raw values under a left-right reflection; default: symmetric (unchanged)."""
    return raw

  @staticmethod
  def _global_entity_id(asset, entity_type: str, local_idx: int) -> int:
    return int(getattr(asset.indexing, _ENTITY_IDS_ATTR[entity_type])[local_idx].item())


class FootFrictionSpec(SimContextSpec):
  """Per-env tangential foot friction read from the first matching geom."""

  name = "foot_friction"
  dim = 1

  def __init__(self) -> None:
    self._geom_idx: int | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"FootFrictionSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    ranges = params["ranges"]
    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    pattern = asset_cfg.geom_names
    if isinstance(pattern, str):
      pat = re.compile(pattern)
      matches = [i for i, name in enumerate(asset.geom_names) if pat.match(name)]
    elif isinstance(pattern, (list, tuple)) and pattern:
      name_set = set(pattern)
      matches = [i for i, name in enumerate(asset.geom_names) if name in name_set]
    else:
      raise ValueError(f"FootFrictionSpec: '{self.name}' has empty geom_names")
    if not matches:
      raise ValueError(
        f"FootFrictionSpec: no geoms in '{asset_cfg.name}' match {pattern!r}"
      )
    self._geom_idx = self._global_entity_id(asset, "geom", matches[0])
    return [ranges[0] if isinstance(ranges, dict) else ranges]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._geom_idx is None:
      raise RuntimeError("FootFrictionSpec.read() called before bind()")
    return env.sim.model.geom_friction[:, self._geom_idx : self._geom_idx + 1, 0]


class CoMOffsetSpec(SimContextSpec):
  """Per-env base CoM offset relative to the nominal ``body_ipos``."""

  name = "base_com"
  dim = 3

  def __init__(self) -> None:
    self._body_id: int | None = None
    self._default_ipos: torch.Tensor | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"CoMOffsetSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    ranges = params["ranges"]
    asset_cfg = params["asset_cfg"]
    body_names = (
      (asset_cfg.body_names,)
      if isinstance(asset_cfg.body_names, str)
      else tuple(asset_cfg.body_names)
    )
    if len(body_names) != 1:
      raise ValueError(
        f"CoMOffsetSpec: expected exactly 1 body_name, got {asset_cfg.body_names!r}"
      )
    body_name = body_names[0]
    asset = env.scene[asset_cfg.name]
    self._body_id = self._global_entity_id(
      asset, "body", asset.body_names.index(body_name)
    )
    default_ipos = env.sim.get_default_field("body_ipos")[self._body_id]
    self._default_ipos = default_ipos.to(env.device).unsqueeze(0)
    return [ranges[i] for i in range(self.dim)]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._body_id is None or self._default_ipos is None:
      raise RuntimeError("CoMOffsetSpec.read() called before bind()")
    return env.sim.model.body_ipos[:, self._body_id, :] - self._default_ipos

  def mirror(self, raw: torch.Tensor, mirror_joints) -> torch.Tensor:
    return raw * raw.new_tensor([1.0, -1.0, 1.0])


class EncoderBiasSpec(SimContextSpec):
  name = "encoder_bias"
  dim = 0

  def __init__(self) -> None:
    self._asset_name: str | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"EncoderBiasSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    self._asset_name = asset_cfg.name
    self.dim = env.scene[self._asset_name].num_joints
    return [params["bias_range"]] * self.dim

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._asset_name is None:
      raise RuntimeError("EncoderBiasSpec.read() called before bind()")
    return env.scene[self._asset_name].data.encoder_bias

  def mirror(self, raw: torch.Tensor, mirror_joints) -> torch.Tensor:
    return mirror_joints(raw)


class ActuatorLagSpec(SimContextSpec):
  """Per-env command lag (physics steps) of each delay group whose lag is random."""

  name = "actuator_lag"
  dim = 0

  def __init__(self) -> None:
    self._buffers: list = []

  @staticmethod
  def random_groups(env: ManagerBasedRlEnv) -> dict:
    """Delay group -> one of its actuators, for groups with a random lag."""
    groups = {}
    for act in env.scene["robot"].actuators:
      if act.has_delay and act.cfg.delay_min_lag < act.cfg.delay_max_lag:
        groups.setdefault(act.cfg.delay_group, act)
    return groups

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    acts = list(self.random_groups(env).values())
    # A group's actuators share the fused group's buffer.
    self._buffers = [a._delay_buffer for a in acts]
    self.dim = len(acts)
    return [(float(a.cfg.delay_min_lag), float(a.cfg.delay_max_lag)) for a in acts]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    # mjlab draws a reset env's lag at its first physics step, after this read (and the
    # motion command's teleport resets it again after the reset events): draw it now,
    # from the buffer's own range, and mjlab keeps it.
    for b in self._buffers:
      draw = torch.randint(b.min_lag, b.max_lag + 1, b.current_lags.shape, device=env.device)
      b.set_lags(torch.where(b._needs_lag, draw, b.current_lags))
    return torch.stack([b.current_lags for b in self._buffers], dim=-1).float()


class SimContext(nn.Module):
  def __init__(self, specs: list[SimContextSpec], ranges: list[tuple[float, float]]):
    super().__init__()
    self.specs = list(specs)
    stats = [_mean_scale(lo, hi) for lo, hi in ranges]
    self.register_buffer("mean", torch.tensor([m for m, _ in stats], dtype=torch.float32))
    self.register_buffer("scale", torch.tensor([s for _, s in stats], dtype=torch.float32))

  @classmethod
  def from_env(cls, env: ManagerBasedRlEnv) -> SimContext:
    """Discover, bind, and normalize active DR events from ``env.cfg.events``."""
    candidates: tuple[type[SimContextSpec], ...] = (
      FootFrictionSpec,
      CoMOffsetSpec,
      EncoderBiasSpec,
    )
    specs = [c() for c in candidates if c.name in env.cfg.events]
    if ActuatorLagSpec.random_groups(env):
      specs.append(ActuatorLagSpec())
    ranges = [r for s in specs for r in s.bind(env)]
    return cls(specs, ranges).to(env.device)

  @property
  def output_dim(self) -> int:
    return sum(spec.dim for spec in self.specs)

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Normalized per-env context ``(num_envs, output_dim)`` in spec order."""
    if not self.specs:
      return torch.zeros((env.num_envs, 0), device=env.device, dtype=torch.float32)
    return (torch.cat([s.read(env) for s in self.specs], -1) - self.mean) / self.scale

  def mirror(self, sim_ctx: torch.Tensor, mirror_joints) -> torch.Tensor:
    """Normalized context under a left-right reflection."""
    raw = sim_ctx * self.scale + self.mean
    parts, offset = [], 0
    for spec in self.specs:
      parts.append(spec.mirror(raw[..., offset : offset + spec.dim], mirror_joints))
      offset += spec.dim
    return (torch.cat(parts, -1) - self.mean) / self.scale

  def find(self, name: str) -> slice | None:
    offset = 0
    for spec in self.specs:
      if spec.name == name:
        return slice(offset, offset + spec.dim)
      offset += spec.dim
    return None

  def denormalize(self, sim_ctx: torch.Tensor, columns: slice) -> torch.Tensor:
    return sim_ctx[..., columns] * self.scale[columns] + self.mean[columns]
