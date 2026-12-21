"""Locomotion observation terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def terrain_clearance(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Vertical clearance of a TerrainHeightSensor's frame(s) above the terrain.

  Generic reader over ``sensor.data.heights``; the sensor's ``frame`` decides
  what is measured (feet, base, ...). Returns [B, F] (or [B, F, N] if the sensor
  uses ``reduction="none"``)."""
  return env.scene[sensor_name].data.heights
