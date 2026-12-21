"""Deployment manifest + ONNX verification for exported policies.

Every exported ONNX gets a sidecar ``<name>.manifest.yaml`` describing its
deployment interface: graph I/O (one ``obs`` input, one ``actions`` output),
the observation as one chronological history (see ``colosseum.utils.observation_layout``
for the vocabulary), the per-joint actuator
parameters, the control period, and the command-term parameters the deployment
must port. The C++ runtime should validate it at load time -- a hard fail on
an I/O or layout mismatch -- so a stale deployment crashes at launch instead of
silently feeding the policy a wrong layout.

``verify_onnx_export`` replays random observations through both the PyTorch
export wrapper and the exported ONNX (onnxruntime) and raises if they diverge.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime as ort
import torch
import yaml
from loguru import logger

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from colosseum.utils.observation_layout import HistoryLayout
  from colosseum.utils.policy import PolicyExport


# ---------------------------------------------------------------------------
# Per-joint deploy gains (actuators section)
# ---------------------------------------------------------------------------

# frictionloss may be left null in the robot cfg (the value lives in the XML);
# the deploy repos use this constant, so emit it when config does not pin one.
DEFAULT_FRICTIONLOSS = 0.03

def _is_pattern(name: str) -> bool:
  """True if a name is a regex pattern rather than a concrete joint name."""
  return any(c in name for c in ".*+?[]()^$|\\")


def _get(node: object, key: str, default: object = None) -> object:
  """Attribute/dict access: works for both config.yaml dicts and live cfg objects."""
  if isinstance(node, dict):
    return node.get(key, default)
  return getattr(node, key, default)


def gains_from_sources(
  actuators: object,
  joint_pos: dict[str, float],
  action_scale: dict[str, float] | float,
) -> dict[str, dict[str, float]]:
  """Per-joint deploy gains from actuator cfgs + default pose + action scale.

  Source-agnostic: ``actuators`` may be config.yaml dicts or live mjlab
  actuator cfg objects (what the manifest extracts from the built env).
  """
  # Concrete joint set (and default pose) comes from the entity's init_state.
  # Actuators may target joints individually (manufacturer set) or by regex group
  # (locomotion set, e.g. ".*Hip_Pitch"); expand patterns against these names.
  joint_names = [j for j in joint_pos if not _is_pattern(j)]
  if not joint_names:
    raise ValueError("no concrete joints in init_state.joint_pos")

  joint_to_act: dict[str, object] = {}
  for act in actuators:
    for pattern in _get(act, "target_names_expr", ()):
      for joint in joint_names:
        if re.fullmatch(pattern, joint):
          joint_to_act[joint] = act

  gains: dict[str, dict[str, float]] = {}
  for joint in joint_names:
    act = joint_to_act.get(joint)
    if act is None:
      continue  # joint has no actuator (held passive) — nothing to deploy
    friction = _get(act, "frictionloss")
    # action_scale: per-joint dict entry, or the scalar if scale is a single value.
    scale = action_scale.get(joint, 0.0) if isinstance(action_scale, dict) else action_scale
    kp, kd = _get(act, "stiffness"), _get(act, "deploy_damping")
    if kd is None:
      kd = _get(act, "damping")
    gains[joint] = {
      "kp": float(kp),
      "kd": float(kd),
      "armature": float(_get(act, "armature")),
      "frictionloss": DEFAULT_FRICTIONLOSS if friction is None else float(friction),
      "effort_limit": float(_get(act, "effort_limit")),
      "default_pos": float(joint_pos[joint]),
      "action_scale": float(scale),
    }
  return gains


def _actuators_section(
  env: ManagerBasedRlEnv,
) -> dict[str, dict[str, float]]:
  """Per-joint deploy gains (kp/kd/default pose/action scale) from the live env."""
  robot = env.scene["robot"]
  actuators = robot.cfg.articulation.actuators
  joint_pos = robot.cfg.init_state.joint_pos
  # The joint-position action term carries the trained action scale (identified
  # by use_default_offset, unique to JointPositionAction).
  action_scale = None
  for name in env.action_manager.active_terms:
    cfg = env.action_manager.get_term(name).cfg
    if hasattr(cfg, "use_default_offset") and hasattr(cfg, "scale"):
      action_scale = cfg.scale
      break
  if action_scale is None:
    raise ValueError("no joint-position action term found")
  return gains_from_sources(actuators, joint_pos, action_scale)


def obs_section(layout: HistoryLayout) -> dict:
  """The ``obs`` section: one frame layout and the number of frames, oldest
  first -- the [1, frames, frame_dim] input the runtime allocates."""
  return {"frames": layout.frames, "frame": [{"term": t, "dim": d} for t, d in layout.terms]}


def _cfg_scalars(cfg: object) -> dict:
  """Scalar fields of a cfg (deployment-relevant params): a live dataclass or
  its config.yaml dict."""
  items = cfg.items() if isinstance(cfg, dict) else ((f.name, getattr(cfg, f.name)) for f in dataclasses.fields(cfg))
  out = {}
  for name, v in items:
    if isinstance(v, (int, float, bool, str)):
      out[name] = v
    elif isinstance(v, (tuple, list)) and v and all(isinstance(x, (int, float)) for x in v):
      out[name] = list(v)
  return out


def _sensors_section(sensor_cfgs: list) -> dict[str, dict]:
  """Scalar fields of every scene sensor cfg, by sensor name: parameters the
  deployment must reproduce (e.g. the ball perception's staleness_horizon).
  ``sensor_cfgs``: live sensor cfgs or their config.yaml dicts."""
  return {_get(cfg, "name"): _cfg_scalars(cfg) for cfg in sensor_cfgs}


def _fingerprint(manifest: dict) -> str:
  keys = ("io", "obs", "actuators", "commands", "action_clip", "raw_action_clip", "sensors")
  canonical = json.dumps({k: manifest.get(k) for k in keys}, sort_keys=True)
  return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _git_sha() -> str:
  root = Path(__file__).resolve().parents[3]
  return subprocess.run(
    ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    check=True,
  ).stdout.strip()


def write_manifest(
  env: ManagerBasedRlEnv,
  policy: PolicyExport,
  out: str | Path,
  task_name: str | None = None,
  wandb_run_id: str | None = None,
  wandb_run_path: str | None = None,
) -> Path:
  """Write the deploy manifest of ``policy`` to ``out``.

  Written by the training process when the run starts, from the env it trains
  in, so it describes exactly that run; every checkpoint's ONNX shares it.
  The actuator section holds the gains the real robot runs: the ones the model
  trains with, except ``kd`` on parallel joints, which is the motor-side value
  (``deploy_damping``; see ``robots/t2/actuators.py``).
  W&B provenance uses the actual initialized run's ID and entity/project/ID
  path, so the exported sidecar can be traced back to its training run.
  """
  out = Path(out)
  unwrapped = getattr(env, "unwrapped", env)

  # Output shapes from one call; verify_onnx_export checks the ONNX against them.
  with torch.no_grad():
    results = policy.model(torch.zeros(policy.layout.shape))
  results = results if isinstance(results, tuple) else (results,)
  io = {
    "inputs": [{"name": "obs", "shape": list(policy.layout.shape)}],
    "outputs": [
      {"name": n, "shape": list(r.shape)}
      for n, r in zip(policy.output_names, results)
    ],
  }

  commands: dict[str, dict] = {}
  for cname in env.command_manager.active_terms:
    commands[cname] = _cfg_scalars(env.command_manager.get_term(cname).cfg)
  lengths = getattr(policy.model, "clip_lengths", None)  # embedded tracking export
  if lengths is not None:
    commands["motion"]["clip_length"] = lengths[0] if len(lengths) == 1 else lengths

  manifest = {
    "model": {
      "task": task_name or unwrapped.__class__.__name__,
      "colosseum_git": _git_sha(),
    },
    "io": io,
    "obs": obs_section(policy.layout),
    "actuators": _actuators_section(env),
    "commands": commands,
    "policy_dt": unwrapped.step_dt,
    "action_clip": getattr(unwrapped.cfg, "action_clip", None),
    "raw_action_clip": getattr(unwrapped.cfg, "raw_action_clip", None),
    "sensors": _sensors_section([s.cfg for s in unwrapped.scene.sensors.values() if getattr(s, "cfg", None) is not None]),
  }
  if wandb_run_id is not None:
    manifest["model"]["wandb_run_id"] = wandb_run_id
  if wandb_run_path is not None:
    manifest["model"]["wandb_run_path"] = wandb_run_path
  manifest["fingerprint"] = _fingerprint(manifest)

  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(yaml.safe_dump(manifest, sort_keys=False))
  logger.info(f"Manifest written: {out} (fingerprint {manifest['fingerprint']})")
  return out


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_onnx_export(
  policy: PolicyExport,
  onnx_path: str | Path,
  steps: int = 64,
  tol: float = 1e-4,
  seed: int = 0,
) -> None:
  """Replay random histories through the PyTorch wrapper and the ONNX.

  This catches EXPORT bugs (a layer that traced wrong), not LAYOUT bugs -- a
  consistently wrong reader gives the same answer on both sides.
  Raises RuntimeError on any signature or numerical mismatch.
  """
  onnx_path = Path(onnx_path)
  shape = policy.layout.shape
  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  inputs = [(i.name, i.shape) for i in sess.get_inputs()]
  out_names = [o.name for o in sess.get_outputs()]
  if inputs != [("obs", list(shape))] or out_names != list(policy.output_names):
    raise RuntimeError(
      f"ONNX signature mismatch for {onnx_path.name}: inputs {inputs} vs "
      f"[('obs', {list(shape)})], outputs {out_names} vs {list(policy.output_names)}"
    )

  gen = torch.Generator().manual_seed(seed)
  max_diff = 0.0
  with torch.no_grad():
    for _ in range(steps):
      obs = torch.randn(shape, generator=gen)
      pt = policy.model(obs)
      pt = pt if isinstance(pt, tuple) else (pt,)
      for p, o in zip(pt, sess.run(out_names, {"obs": obs.numpy()})):
        # Relative above 1: random histories can drive outputs far past real ones.
        diff = np.abs(p.numpy() - o) / np.maximum(1.0, np.abs(o))
        # max(0.0, nan) is 0.0, so a NaN would otherwise pass.
        if not np.isfinite(diff).all():
          raise RuntimeError(f"nonfinite output verifying {onnx_path.name}")
        max_diff = max(max_diff, float(diff.max()))
  if max_diff > tol:
    raise RuntimeError(
      f"ONNX vs PyTorch wrapper mismatch for {onnx_path.name}: "
      f"max abs diff {max_diff:.3e} > {tol:.1e}"
    )

  logger.success(
    f"ONNX verified ({steps} steps, max diff {max_diff:.2e}): {onnx_path.name}\n"
    f"  obs {list(shape)} -> {', '.join(out_names)}"
  )


__all__ = ["write_manifest", "verify_onnx_export"]
