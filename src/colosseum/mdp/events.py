"""Event terms."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.dr._core import _randomize_model_field
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields



@requires_model_fields("geom_solref")
def geom_contact_timeconst(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  timeconst_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  distribution: str = "log_uniform",
) -> None:
  """Randomize contact softness via solref[0] (timeconst; larger = softer, deeper sink).

  The higher-priority geom's solref wins, so the T1 soles (priority 1) set every
  foot-ground contact. Keep timeconst >= 2x the physics dt (0.01 at 5 ms).
  """
  _randomize_model_field(
    env,
    env_ids,
    "geom_solref",
    entity_type="geom",
    ranges={0: timeconst_range},
    distribution=distribution,
    operation="abs",
    asset_cfg=asset_cfg,
    axes=[0],
    shared_random=True,
    valid_axes=[0, 1],
  )


@requires_model_fields(
  "qpos0",
  "dof_frictionloss",
  "dof_armature",
  "body_mass",
  "body_ipos",
  "body_inertia",
  "body_iquat",
)
def mirror_left_to_right(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  flip_sign_joint_names: Sequence[str],
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  joint_pairs: dict[str, str] | None = None,
  body_pairs: dict[str, str] | None = None,
) -> None:
  """Copy each left joint/body's randomized values onto its right partner, mirrored, so
  both sides of a robot are equal. Must come after the startup randomization terms.
  ``joint_pairs``/``body_pairs`` map left -> right names; omitted, partners come from
  ``left_``/``right_`` names (the T2's)."""
  del env_ids  # startup: all envs
  asset = env.scene[asset_cfg.name]
  model, idx = env.sim.model, asset.indexing
  names = list(asset.joint_names)
  if joint_pairs is None:
    joint_pairs = {n: n.replace("left_", "right_", 1) for n in names if n.startswith("left_")}
  left = [names.index(n) for n in joint_pairs]
  right = [names.index(n) for n in joint_pairs.values()]
  sign = torch.tensor(
    [-1.0 if names[i] in flip_sign_joint_names else 1.0 for i in left], device=env.device
  )
  bias = asset.data.encoder_bias
  bias[:, right] = sign * bias[:, left]
  ql, qr = idx.joint_q_adr[left], idx.joint_q_adr[right]
  nominal = env.sim.get_default_field("qpos0")
  model.qpos0[:, qr] = nominal[qr] + sign * (model.qpos0[:, ql] - nominal[ql])
  vl, vr = idx.joint_v_adr[left], idx.joint_v_adr[right]
  model.dof_frictionloss[:, vr] = model.dof_frictionloss[:, vl]
  model.dof_armature[:, vr] = model.dof_armature[:, vl]
  # Actuator gains and torque limits are per-env tensors on each actuator.
  slot = {int(t): (a, k) for a in asset.actuators for k, t in enumerate(a.target_ids)}
  for left_id, right_id in zip(left, right):
    (al, kl), (ar, kr) = slot[left_id], slot[right_id]
    ar.stiffness[:, kr] = al.stiffness[:, kl]
    ar.damping[:, kr] = al.damping[:, kl]
    ar.force_limit[:, kr] = al.force_limit[:, kl]
  bodies = list(asset.body_names)
  if body_pairs is None:
    body_pairs = {n: n.replace("left_", "right_", 1) for n in bodies if "left_" in n}
  bl = [bodies.index(n) for n in body_pairs]
  br = [bodies.index(n) for n in body_pairs.values()]
  gl, gr = idx.body_ids[bl], idx.body_ids[br]
  model.body_mass[:, gr] = model.body_mass[:, gl]
  model.body_inertia[:, gr] = model.body_inertia[:, gl]
  # Reflection about the sagittal plane: y flips, and so does the inertia frame.
  model.body_ipos[:, gr] = model.body_ipos[:, gl] * torch.tensor([1.0, -1.0, 1.0], device=env.device)
  model.body_iquat[:, gr] = model.body_iquat[:, gl] * torch.tensor([1.0, -1.0, 1.0, -1.0], device=env.device)
