"""Export a tracking checkpoint with its reference clip embedded in the ONNX graph.

Replaces the 680-float goal window (motion_command_window + motion_anchor_ori_window_b)
with two compact runtime terms:
  - clip_step (1): current clip frame index (float, rounded & clamped inside ONNX)
  - rel_rpy   (3): robot IMU [roll, pitch, yaw - start_yaw] (ZYX intrinsic)

At export time, the clip's anchor quaternions are pre-rotated by inv(yaw_quat(frame_0))
so runtime yaw alignment is simply ``yaw - start_yaw``.

Example:
  pixi run python -m colosseum.scripts.deploy.export_tracking_onnx \
      --policy t2-tracking --version <name> \
      --model-path <checkout>/models \
      --config-root <checkout>/config \
      --slot Tracking
"""

from __future__ import annotations

import re
import argparse
import copy
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from loguru import logger
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat
from torch import nn

from colosseum.algorithm.ppo.networks import PpoActor
from colosseum.algorithm.normalization import EmpiricalNormalization
from colosseum.config.types.networks import PpoActorConfig
from colosseum.utils.manifest import _fingerprint
from colosseum.utils.model_registry import MODELS_DIR, ModelRegistry

GOAL_NUM_FRAMES = 10
GOAL_STRIDE = 5


def _rpy_to_quat_zyx(rpy: torch.Tensor) -> torch.Tensor:
  """Intrinsic ZYX Euler [roll, pitch, yaw] -> wxyz quaternion."""
  half = rpy * 0.5
  cr, sr = torch.cos(half[..., 0]), torch.sin(half[..., 0])
  cp, sp = torch.cos(half[..., 1]), torch.sin(half[..., 1])
  cy, sy = torch.cos(half[..., 2]), torch.sin(half[..., 2])
  w = cr * cp * cy + sr * sp * sy
  x = sr * cp * cy - cr * sp * sy
  y = cr * sp * cy + sr * cp * sy
  z = cr * cp * sy - sr * sp * cy
  return torch.stack([w, x, y, z], dim=-1)


def _quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
  w1, x1, y1, z1 = q1.unbind(-1)
  w2, x2, y2, z2 = q2.unbind(-1)
  return torch.stack(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    dim=-1,
  )


def _rot6d_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
  """First two columns of the 3x3 rotation matrix, flattened row-major (matches mjlab)."""
  w, x, y, z = q.unbind(-1)
  r00 = 1.0 - 2.0 * (y * y + z * z)
  r01 = 2.0 * (x * y - w * z)
  r10 = 2.0 * (x * y + w * z)
  r11 = 1.0 - 2.0 * (x * x + z * z)
  r20 = 2.0 * (x * z - w * y)
  r21 = 2.0 * (y * z + w * x)
  return torch.stack([r00, r01, r10, r11, r20, r21], dim=-1)


class TrackingEmbeddedInference(nn.Module):
  """Wraps a trained tracking PPO actor + normalizer with an embedded motion clip."""

  def __init__(
    self,
    actor: PpoActor,
    normalizer: EmpiricalNormalization,
    proprio_dims: list[int],
    frames: int,
    clip_joint_pos: torch.Tensor,
    clip_joint_vel: torch.Tensor,
    clip_anchor_quat: torch.Tensor,
    num_goal_frames: int = GOAL_NUM_FRAMES,
    goal_stride: int = GOAL_STRIDE,
  ):
    super().__init__()
    self.actor = actor.cpu().eval()
    self.normalizer = normalizer.cpu().eval()
    self.proprio_dims = list(proprio_dims)
    self.proprio_dim = sum(proprio_dims)
    self.frames = frames
    self.max_frame = int(clip_joint_pos.shape[0]) - 1

    self.register_buffer("clip_joint_pos", clip_joint_pos.float().contiguous())
    self.register_buffer("clip_joint_vel", clip_joint_vel.float().contiguous())
    self.register_buffer("clip_anchor_quat", clip_anchor_quat.float().contiguous())
    self.register_buffer(
      "goal_offsets",
      torch.arange(num_goal_frames, dtype=torch.int32) * goal_stride,
    )

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    # obs: [B, frames, proprio_dim + 1 (clip_step) + 3 (rel_rpy)]
    bsz = obs.shape[0]
    proprio = obs[:, :, : self.proprio_dim]
    proprio_flat = torch.cat(
      [t.reshape(bsz, -1) for t in proprio.split(self.proprio_dims, dim=-1)],
      dim=-1,
    )

    newest = obs[:, -1, :]
    step_f = newest[:, self.proprio_dim]
    rel_rpy = newest[:, self.proprio_dim + 1 : self.proprio_dim + 4]

    # Use int32 for Gather indices so TensorRT handles it without int64 fallback.
    step_i = torch.round(step_f).to(torch.int32)
    idx = torch.clamp(step_i[:, None] + self.goal_offsets[None, :], 0, self.max_frame)

    q_ref = self.clip_joint_pos[idx]
    qd_ref = self.clip_joint_vel[idx]
    cmd_window = torch.cat([q_ref, qd_ref], dim=-1).reshape(bsz, -1)

    q_robot = _rpy_to_quat_zyx(rel_rpy)
    w, x, y, z = q_robot.unbind(-1)
    inv_robot = torch.stack([w, -x, -y, -z], dim=-1)
    target_q = self.clip_anchor_quat[idx]
    rel_q = _quat_mul_wxyz(inv_robot[:, None, :], target_q)
    ori_window = _rot6d_from_quat_wxyz(rel_q).reshape(bsz, -1)

    x_in = torch.cat([proprio_flat, cmd_window, ori_window], dim=-1)
    return self.actor.act_inference(self.normalizer(x_in))


def _resolve_motion_file(manifest: dict, override: Path | None) -> Path:
  if override is not None:
    if not override.is_file():
      raise FileNotFoundError(f"Motion file not found: {override}")
    return override
  raw = Path(manifest["commands"]["motion"]["motion_file"])
  if raw.is_file():
    return raw
  # Older models: motions/<robot>/<task>/<stage>/<set>/ before sets left the tasks.
  alt = Path(re.sub(r"/motions/(t[12])/[^/]+/(retargeted|tracked)/", r"/motions/\1/\2/", str(raw)))
  if alt.is_file():
    return alt
  raise FileNotFoundError(f"Motion file not found: {raw} (also checked {alt})")


def _load_clip(motion_path: Path, manifest: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  data = np.load(motion_path)
  manifest_joints = list(manifest["actuators"].keys())
  clip_joints = [str(j) for j in data["joint_names"]]
  if clip_joints != manifest_joints:
    # Reorder clip joints into manifest order if needed.
    index = [clip_joints.index(j) for j in manifest_joints]
    joint_pos = data["joint_pos"][:, index]
    joint_vel = data["joint_vel"][:, index]
  else:
    joint_pos = data["joint_pos"]
    joint_vel = data["joint_vel"]

  anchor_name = manifest["commands"]["motion"].get("anchor_body_name", "trunk")
  body_names = [str(b) for b in data["body_names"]]
  anchor_idx = body_names.index(anchor_name)
  raw_quat = torch.tensor(data["body_quat_w"][:, anchor_idx], dtype=torch.float32)
  raw_quat = raw_quat / raw_quat.norm(dim=-1, keepdim=True)

  # Pre-rotate clip anchor quaternions by inv(yaw_quat(frame_0)) so runtime
  # yaw alignment is simply yaw - start_yaw.
  yaw0 = yaw_quat(raw_quat[0:1])
  aligned_quat = quat_mul(quat_inv(yaw0).expand_as(raw_quat), raw_quat)
  aligned_quat = aligned_quat / aligned_quat.norm(dim=-1, keepdim=True)

  return (
    torch.tensor(joint_pos, dtype=torch.float32),
    torch.tensor(joint_vel, dtype=torch.float32),
    aligned_quat,
    raw_quat,
  )


def _verify_against_original(
  orig_onnx: Path,
  embedded_onnx: Path,
  frames: int,
  proprio_dim: int,
  clip_q: torch.Tensor,
  clip_qd: torch.Tensor,
  raw_quat: torch.Tensor,
  steps: int = 64,
  tol: float = 1e-4,
) -> None:
  sess_orig = ort.InferenceSession(str(orig_onnx), providers=["CPUExecutionProvider"])
  sess_emb = ort.InferenceSession(str(embedded_onnx), providers=["CPUExecutionProvider"])

  total = clip_q.shape[0]
  offsets = torch.arange(GOAL_NUM_FRAMES, dtype=torch.long) * GOAL_STRIDE
  rng = np.random.default_rng(0)
  max_diff = 0.0

  for _ in range(steps):
    proprio = rng.standard_normal((1, frames, proprio_dim)).astype(np.float32)
    step = int(rng.integers(0, total + 10))  # include clamped frames past end
    start_yaw = float(rng.uniform(-np.pi, np.pi))
    roll = float(rng.uniform(-0.4, 0.4))
    pitch = float(rng.uniform(-0.4, 0.4))
    yaw = float(rng.uniform(-np.pi, np.pi))

    # Original 771-dim input using colosseum's exact yaw_offset formula.
    idx = (torch.tensor([step])[:, None] + offsets[None, :]).clamp(0, total - 1)[0]
    cmd_win = torch.cat([clip_q[idx], clip_qd[idx]], dim=-1).reshape(1, -1)

    q_robot = _rpy_to_quat_zyx(torch.tensor([[roll, pitch, yaw]], dtype=torch.float32))
    q_start_yaw = _rpy_to_quat_zyx(torch.tensor([[0.0, 0.0, start_yaw]], dtype=torch.float32))
    yaw_offset = quat_mul(q_start_yaw, quat_inv(yaw_quat(raw_quat[0:1])))
    target_q = quat_mul(yaw_offset.expand(GOAL_NUM_FRAMES, 4), raw_quat[idx])
    rel_q = quat_mul(quat_inv(q_robot).expand(GOAL_NUM_FRAMES, 4), target_q)
    ori_win = matrix_from_quat(rel_q)[..., :2].flatten(-2).reshape(1, -1)

    orig_obs = np.zeros((1, frames, proprio_dim + 620 + 60), dtype=np.float32)
    orig_obs[:, :, :proprio_dim] = proprio
    orig_obs[:, -1, proprio_dim : proprio_dim + 620] = cmd_win.numpy()
    orig_obs[:, -1, proprio_dim + 620 :] = ori_win.numpy()

    # Embedded 95-dim input: runtime passes clip_step and [roll, pitch, yaw - start_yaw].
    emb_obs = np.zeros((1, frames, proprio_dim + 4), dtype=np.float32)
    emb_obs[:, :, :proprio_dim] = proprio
    emb_obs[:, -1, proprio_dim] = float(step)
    emb_obs[:, -1, proprio_dim + 1 : proprio_dim + 4] = [roll, pitch, yaw - start_yaw]

    out_orig = sess_orig.run(["actions"], {"obs": orig_obs})[0]
    out_emb = sess_emb.run(["actions"], {"obs": emb_obs})[0]
    diff = float(np.max(np.abs(out_orig - out_emb)))
    max_diff = max(max_diff, diff)

  if max_diff > tol:
    raise RuntimeError(f"Embedded ONNX diverges from original ONNX: max diff {max_diff:.3e} > {tol:.1e}")
  logger.success(f"Parity verified vs original ONNX ({steps} steps, max abs diff {max_diff:.2e})")


def export_tracking_embedded(
  policy: str,
  version: str,
  motion_override: Path | None = None,
  model_path: Path | None = None,
  config_root: Path | None = None,
  slot: str | None = None,
) -> Path:
  if (config_root is None) != (slot is None):
    raise ValueError("--config-root and --slot go together")

  entry = ModelRegistry.get(policy, version)
  if entry is None:
    raise KeyError(f"No registered model {policy}/{version}")

  orig_onnx = MODELS_DIR / policy / entry["file"]
  orig_manifest_path = orig_onnx.with_suffix(".manifest.yaml")
  ckpt_path = orig_onnx.with_suffix(".pt")
  for p in (orig_onnx, orig_manifest_path, ckpt_path):
    if not p.is_file():
      raise FileNotFoundError(f"{p} not found")

  manifest = yaml.safe_load(orig_manifest_path.read_text())
  motion_path = _resolve_motion_file(manifest, motion_override)
  clip_q, clip_qd, aligned_quat, raw_quat = _load_clip(motion_path, manifest)

  frames = int(manifest["obs"]["frames"])
  frame_terms = manifest["obs"]["frame"]
  proprio_terms = [
    t for t in frame_terms if t["term"] not in ("motion_command_window", "motion_anchor_ori_window_b")
  ]
  proprio_dims = [int(t["dim"]) for t in proprio_terms]
  proprio_dim = sum(proprio_dims)

  ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  norm_sd = ckpt["actor_obs_normalizer_state_dict"]
  actor_sd = ckpt["actor_state_dict"]
  obs_dim = int(norm_sd["_mean"].shape[-1])
  action_dim = int(actor_sd["mean_head.bias"].shape[0])

  hidden_layers = [
    int(actor_sd[f"backbone.{i}.weight"].shape[0])
    for i in range(0, 20, 2)
    if f"backbone.{i}.weight" in actor_sd
  ]
  actor = PpoActor(
    obs_dim=obs_dim,
    action_dim=action_dim,
    config=PpoActorConfig(hidden_layers=hidden_layers, activation="elu"),
  )
  actor.load_state_dict(actor_sd)
  normalizer = EmpiricalNormalization(obs_dim)
  normalizer.load_state_dict(norm_sd)

  wrapper = TrackingEmbeddedInference(
    actor=actor,
    normalizer=normalizer,
    proprio_dims=proprio_dims,
    frames=frames,
    clip_joint_pos=clip_q,
    clip_joint_vel=clip_qd,
    clip_anchor_quat=aligned_quat,
  )

  out_onnx = orig_onnx.with_name(f"{orig_onnx.stem}_embedded.onnx")
  out_manifest_path = out_onnx.with_suffix(".manifest.yaml")

  dummy = torch.zeros((1, frames, proprio_dim + 4), dtype=torch.float32)
  with torch.no_grad():
    traced = torch.jit.trace(wrapper, dummy)
  torch.onnx.export(
    traced,
    (dummy,),
    str(out_onnx),
    export_params=True,
    opset_version=18,
    input_names=["obs"],
    output_names=["actions"],
    external_data=False,
    dynamo=False,
  )
  logger.info(f"Exported embedded tracking ONNX: {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB)")

  _verify_against_original(
    orig_onnx, out_onnx, frames, proprio_dim, clip_q, clip_qd, raw_quat
  )

  new_manifest = copy.deepcopy(manifest)
  new_frame = proprio_terms + [
    {"term": "clip_step", "dim": 1},
    {"term": "rel_rpy", "dim": 3},
  ]
  new_manifest["obs"] = {"frames": frames, "frame": new_frame}
  new_manifest["io"]["inputs"] = [{"name": "obs", "shape": [1, frames, proprio_dim + 4]}]
  new_manifest.setdefault("commands", {}).setdefault("motion", {})["clip_length"] = int(clip_q.shape[0])
  new_manifest["fingerprint"] = _fingerprint(new_manifest)
  out_manifest_path.write_text(yaml.safe_dump(new_manifest, sort_keys=False))
  logger.info(f"Wrote embedded manifest: {out_manifest_path}")

  if model_path is not None:
    models_yamls = sorted(config_root.rglob("models.yaml")) if slot else []
    if slot and len(models_yamls) != 1:
      raise FileNotFoundError(f"Expected exactly one models.yaml under {config_root}, found {models_yamls}")
    robot = policy.split("-", 1)[0]
    relative = Path(policy) / version / out_onnx.name
    target = model_path / "rl" / robot / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_onnx, target)
    shutil.copy2(out_manifest_path, target.with_suffix(".manifest.yaml"))
    logger.success(f"Copied embedded tracker to {target}")
    if slot:
      cfg = yaml.safe_load(models_yamls[0].read_text()) or {}
      cfg.setdefault(robot, {})[slot] = relative.as_posix()
      models_yamls[0].write_text(yaml.safe_dump(cfg, sort_keys=False))
      logger.success(f"Selected {robot}.{slot} = {relative} in {models_yamls[0]}")

  return out_onnx


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--policy", required=True)
  parser.add_argument("--version", required=True)
  parser.add_argument("--motion", type=Path, help="Override motion .npz path")
  parser.add_argument("--model-path", type=Path, help="Deploy checkout SPQR_MODEL_PATH")
  parser.add_argument("--config-root", type=Path, help="Deploy checkout SPQR_CONFIG_ROOT")
  parser.add_argument("--slot", help="Body-policy slot in models.yaml (e.g. Tracking)")
  args = parser.parse_args()
  export_tracking_embedded(
    args.policy,
    args.version,
    motion_override=args.motion.expanduser() if args.motion else None,
    model_path=args.model_path.expanduser() if args.model_path else None,
    config_root=args.config_root.expanduser() if args.config_root else None,
    slot=args.slot,
  )


if __name__ == "__main__":
  main()
