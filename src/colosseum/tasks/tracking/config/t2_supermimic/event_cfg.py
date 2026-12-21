"""Events for t2-tracking-supermimic: upstream SuperMimic's minimal startup DR (foot friction,
base COM, encoder bias), all exposed to SimContext."""

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from colosseum.robots.t2.constants import BASE_BODY_NAME, FOOT_GEOM_NAMES


def events(play: bool = False) -> dict[str, EventTermCfg]:
  if play:
    return {}
  return {
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_NAMES),
        "ranges": {0: (0.3, 1.6)},
        "axes": [0],
        "operation": "abs",
        "shared_random": True,
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY_NAME,)),
        "ranges": {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.03, 0.03)},
        "operation": "add",
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
    ),
  }
