# Adapted from SuperMimic (github.com/HybridRobotics/supermimic, Apache-2.0); modified for
# Colosseum's BaseAlgorithm and the Booster T2.
"""SuperMimic: differentiable world-model + BPTT whole-body motion tracking."""

from colosseum.algorithm.supermimic.algorithm import SuperMimic, WorldModel
from colosseum.algorithm.supermimic.utils import pack_motion_clips

__all__ = [
  "SuperMimic",
  "WorldModel",
  "pack_motion_clips",
]
