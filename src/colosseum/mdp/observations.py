"""Layer 1: Universal observation functions (robot-agnostic).

These pure functions work across all robots and tasks, depending only on
torch and math utilities. They can be used in both training and deployment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

from colosseum.utils.math import quat_apply_inverse


# ---------------------------------------------------------------------------
# Layer 1: pure math functions (no env dependency)
# ---------------------------------------------------------------------------


def base_height(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Base link height above the terrain floor (env origin Z). Returns [num_envs, 1]."""
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return height.unsqueeze(-1)


# ---------------------------------------------------------------------------
# Privileged critic observations
# ---------------------------------------------------------------------------

def base_external_force(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="Trunk"),
  body_frame: bool = False,
) -> torch.Tensor:
  """External force currently applied to the base body (booster push_force). [N, 3].
  World frame, or the base frame with ``body_frame`` (mirrorable: y flips)."""
  asset: Entity = env.scene[asset_cfg.name]
  f = asset.data.body_external_force[:, asset_cfg.body_ids[0]]
  return quat_apply_inverse(asset.data.root_link_quat_w, f) if body_frame else f


def base_external_torque(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="Trunk"),
  body_frame: bool = False,
) -> torch.Tensor:
  """External torque currently applied to the base body (booster push_torque). [N, 3].
  World frame, or the base frame with ``body_frame`` (mirrorable: x and z flip)."""
  asset: Entity = env.scene[asset_cfg.name]
  t = asset.data.body_external_torque[:, asset_cfg.body_ids[0]]
  return quat_apply_inverse(asset.data.root_link_quat_w, t) if body_frame else t


def geom_friction(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  axis: int = 0,
) -> torch.Tensor:
  """Friction of the given geoms along one MuJoCo friction axis. [N, len(geom_ids)].

  Reads the per-env randomized model field (written by the ``dr.geom_friction``
  event term), so with friction DR enabled the critic/estimator see the actual
  per-episode value. ``asset_cfg.geom_ids`` are entity-local; the model field is
  indexed by global geom id, converted via the entity's indexing (same as DR).

  ``axis`` selects the MuJoCo friction triple: 0 = sliding (tangential),
  1 = torsional, 2 = rolling. The default is sliding, which is the right axis
  for the feet. The BALL must use ``axis=2``: its DR term randomizes axes 0 and
  2, and the rolling coefficient is the one that sets the ball's deceleration --
  i.e. the only one with an observable signature in a perception window.
  """
  asset: Entity = env.scene[asset_cfg.name]
  geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids]
  return env.sim.model.geom_friction[:, geom_ids, axis]


_BASE_NOMINAL_CACHE: dict = {}


def base_mass_com_offset(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="Trunk"),
) -> torch.Tensor:
  """Base com-offset (3) and mass-offset (1) from the nominal model (booster
  base_mass_scaled). Per-env perturbed model field minus the nominal compiled
  value, so it reflects exactly the startup DR applied to the base body. [N, 4]."""
  asset: Entity = env.scene[asset_cfg.name]
  gid = int(asset.indexing.body_ids[asset_cfg.body_ids[0]])
  model = env.sim.model
  # Nominal (pre-DR) values from the compiled MjModel, cached per (model, body).
  key = (id(env.sim.mj_model), gid)
  nominal = _BASE_NOMINAL_CACHE.get(key)
  if nominal is None:
    mjm = env.sim.mj_model
    dev, dt = model.body_mass.device, model.body_mass.dtype
    com_def = torch.as_tensor(mjm.body_ipos[gid], device=dev, dtype=dt)
    mass_def = torch.as_tensor(float(mjm.body_mass[gid]), device=dev, dtype=dt)
    nominal = (com_def, mass_def)
    _BASE_NOMINAL_CACHE[key] = nominal
  com_def, mass_def = nominal
  com_delta = model.body_ipos[:, gid, :] - com_def
  mass_delta = (model.body_mass[:, gid] - mass_def).unsqueeze(-1)
  return torch.cat([com_delta, mass_delta], dim=-1)


__all__ = [
  "base_height",
  "quat_apply_inverse",
]
