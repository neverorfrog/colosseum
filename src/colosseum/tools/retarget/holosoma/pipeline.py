"""Cascaded retargeting of a motion set's clips onto the T2, as holosoma's ``pipeline.py``:
calibrated 50 Hz targets, GMR, One-Euro smoothing of the joints, spike repair and the
contact-aware root lift. Each clip lands in ``motions/t2/retargeted/<output set>`` in the
``motions.save`` format, with a json of its repair reports; admission is ``retarget/qc.py``.

Source: BONES-SEED SoMA BVHs.

Usage:
    pixi run -e retarget python -m colosseum.tools.retarget.holosoma.pipeline \
      --set bones --output-set bones-holosoma --clips Loop_Forward_Walk_001__A017
"""

from __future__ import annotations

import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import tyro
from loguru import logger

from colosseum.tools.retarget import process_motions as pm
from colosseum.tools.retarget import qc
from colosseum.tools.retarget.holosoma import source as S
from colosseum.tools.retarget.holosoma import support
from colosseum.tools.retarget.holosoma.config import PipelineConfig
from colosseum.tools.retarget.holosoma.gmr import GmrRetargeter
from colosseum.tools.retarget.holosoma.smoothing import one_euro_filter
from colosseum.tools.retarget.holosoma.spike_repair import repair_kinematic_spikes
from colosseum.utils import motions

FPS = S.TARGET_FPS


def load_source(clip: motions.Clip) -> S.SourceMotion:
  if clip.source.startswith("bones-seed/"):
    return S.from_soma_bvh(motions.source(clip), clip)
  raise ValueError(f"{clip.name}: no cascaded source for {clip.source}")


def ground_heights(auditor: qc.CollisionAuditor, qpos: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
  """Per frame: lowest collision geometry overall, and of each contact body."""
  m, d = auditor.model, auditor.data
  groups = {name: [g for g in auditor.geoms if m.geom_bodyid[g] == m.body(body).id] for name, body in support.CONTACT_BODIES.items()}
  lowest = np.empty(len(qpos))
  bodies = {name: np.empty(len(qpos)) for name in groups}
  for f, values in enumerate(qpos):
    d.qpos[:] = values
    mujoco.mj_kinematics(m, d)
    z = {g: auditor._lowest_z(g) for g in auditor.geoms}
    lowest[f] = min(z.values())
    for name, geoms in groups.items():
      bodies[name][f] = min(z[g] for g in geoms)
  return lowest, bodies


def retarget(source: S.SourceMotion, config: PipelineConfig) -> tuple[np.ndarray, dict]:
  """50 Hz qpos of one source and the reports of its repairs; raises when the lift is rejected."""
  targets = S.targets(source)
  raw = GmrRetargeter(config.gmr).retarget(targets.frames)
  qpos = raw.copy()
  smoothing = config.smoothing
  if smoothing.enabled:
    qpos[:, 7:] = one_euro_filter(raw[:, 7:], fps=FPS, mincutoff_hz=smoothing.mincutoff_hz, beta=smoothing.beta,
                                  dcutoff_hz=smoothing.dcutoff_hz)
  auditor = qc.CollisionAuditor()
  repair = config.repair
  spikes = None
  if repair.spike_repair:
    qpos, spikes = repair_kinematic_spikes(qpos, fps=FPS, limits=qc.GateConfig().kinematic_limits(),
                                           joint_lower=auditor.joint_lower, joint_upper=auditor.joint_upper,
                                           max_extension_frames=repair.spike_repair_max_extension_frames)
  lowest, bodies = ground_heights(auditor, qpos)
  correction, lift = support.contact_aware_root_z_correction(
    lowest, bodies, targets.contacts, target_clearance_m=repair.ground_clearance_m,
    airborne_clearance_m=repair.airborne_clearance_m, fps=FPS, max_correction_m=repair.max_root_z_correction_m,
    max_velocity_m_s=repair.max_root_z_correction_speed_m_s,
    max_acceleration_m_s2=repair.max_root_z_correction_acceleration_m_s2,
    penetration_tolerance_m=repair.penetration_tolerance_m)
  qpos[:, 2] += correction
  return qpos, {"spike_repair": spikes, "root_lift": lift}


def _run(clip: motions.Clip, out: Path, config: PipelineConfig) -> str:
  began = time.time()
  record = {"clip": clip.name, "source": clip.source}
  try:
    qpos, reports = retarget(load_source(clip), config)
    model = mujoco.MjModel.from_xml_path(str(pm.ROBOTS["t2"].xml))
    motions.save(model, pm.ROBOTS["t2"].joint_names, qpos, FPS, out / f"{clip.name}.npz")
    record |= {"status": "success", "frames": len(qpos), **reports}
  except Exception as error:  # a failed clip is recorded, the set goes on
    record |= {"status": "failed", "error": repr(error)}
  record["elapsed_s"] = time.time() - began
  (out / f"{clip.name}.json").write_text(json.dumps(record, indent=2))
  return f"{clip.name}: {record['status']} in {record['elapsed_s']:.0f} s" + (f" ({record['error']})" if "error" in record else "")


@dataclasses.dataclass
class CascadedConfig:
  set: str
  output_set: str
  """Folder under ``motions/t2/retargeted``; never the set itself."""
  clips: tuple[str, ...] = ()
  """Clip names; empty: every BONES-SEED clip of the set."""
  workers: int = 8
  pipeline: PipelineConfig = dataclasses.field(default_factory=PipelineConfig)


def main(cfg: CascadedConfig) -> None:
  if cfg.output_set == cfg.set:
    raise ValueError("output_set must differ from the set: the cascaded retargeter is not the set's retargeter")
  clips = [c for c in motions.load(cfg.set).clips if c.source.startswith("bones-seed/")]
  if cfg.clips:
    clips = [c for c in clips if c.name in cfg.clips]
  out = motions.motion_dir("t2", cfg.output_set)
  out.mkdir(parents=True, exist_ok=True)
  logger.info(f"{len(clips)} clips -> {out}")
  with ProcessPoolExecutor(cfg.workers) as pool:
    for line in pool.map(_run, clips, [out] * len(clips), [cfg.pipeline] * len(clips)):
      logger.info(line)


if __name__ == "__main__":
  main(tyro.cli(CascadedConfig))
