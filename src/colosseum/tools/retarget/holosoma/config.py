"""Settings of the cascaded retargeter; the defaults are holosoma's corpus preset."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class GmrConfig:
  initialization_steps: int = 10
  """Solves of the first frame before it is emitted, so the model's default pose does not leak in."""
  max_iterations: int = 10
  """Extra IK iterations per frame while the task error still drops by more than 1e-3."""
  damping: float = 0.5
  solver: str = "daqp"
  pelvis_position_scale: float = 0.1
  """Scale on the pelvis position weight, so the feet win when pelvis height and legs disagree."""
  core_orientation_scale: float = 1.0
  feet_orientation_scale: float = 0.3
  hand_orientation_scale: float = 0.0
  posture_weight: float = 0.05
  """Weight of a task holding each frame near the previous frame's solution."""
  collision_gain: float = 0.85
  """Share of the remaining distance to the margin a geom pair may close per solve."""
  collision_min_distance_m: float = 0.002
  collision_detection_distance_m: float = 0.05
  initialization_detection_distance_m: float = 1.0
  ground_avoidance: bool = True


@dataclasses.dataclass(frozen=True)
class SmoothingConfig:
  """Causal One-Euro filter on the joint angles; the root is not filtered."""

  enabled: bool = True
  mincutoff_hz: float = 1.2
  beta: float = 0.4
  dcutoff_hz: float = 1.0


@dataclasses.dataclass(frozen=True)
class RepairConfig:
  spike_repair: bool = True
  spike_repair_max_extension_frames: int = 12
  ground_clearance_m: float = 0.003
  """Clearance of the lowest collision geometry after the root lift."""
  airborne_clearance_m: float = 0.05
  """A supporting foot may be lifted up to this height."""
  max_root_z_correction_m: float = 0.25
  max_root_z_correction_speed_m_s: float = 3.0
  max_root_z_correction_acceleration_m_s2: float = 150.0
  penetration_tolerance_m: float = 0.005
  """Lift shortfall clipped to the support cap; beyond it the clip is rejected (the non-foot ground gate)."""


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
  gmr: GmrConfig = dataclasses.field(default_factory=GmrConfig)
  smoothing: SmoothingConfig = dataclasses.field(default_factory=SmoothingConfig)
  repair: RepairConfig = dataclasses.field(default_factory=RepairConfig)
