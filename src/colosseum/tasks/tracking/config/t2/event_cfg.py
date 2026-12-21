"""Events for t2-tracking: physics randomization plus BeyondMimic pushes."""

from mjlab.envs.mdp import dr
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from colosseum.mdp.events import geom_contact_timeconst, mirror_left_to_right
from colosseum.robots.t2.constants import (
  BASE_BODY_NAME,
  FLIP_SIGN_JOINT_NAMES,
  FOOT_GEOM_NAMES,
)

from .cat_cfg import VELOCITY_RANGE


def events(play: bool = False) -> dict[str, EventTermCfg]:
  if play:
    return {}
  return {
    # ------------------------------------------------------------------ #
    # RESET — contact randomization                                      #
    # ------------------------------------------------------------------ #
    "foot_friction": EventTermCfg(
      mode="reset",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_NAMES),
        "ranges": {0: (0.3, 1.5)},
        "axes": [0],
        "operation": "abs",
        "shared_random": True,
      },
    ),
    "foot_compliance": EventTermCfg(
      mode="reset",
      func=geom_contact_timeconst,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_NAMES),
        "timeconst_range": (0.01, 0.05),
      },
    ),
    # ------------------------------------------------------------------ #
    # INTERVAL — disturbances                                            #
    # ------------------------------------------------------------------ #
    "push_robot": EventTermCfg(
      func=push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.0, 3.0),
      params={"velocity_range": VELOCITY_RANGE},
    ),
    # ------------------------------------------------------------------ #
    # STARTUP — persistent per-env physics randomization                 #
    # ------------------------------------------------------------------ #
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
    ),
    "joint_default_pos": EventTermCfg(
      mode="startup",
      func=dr.joint_default_pos,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "ranges": (-0.01, 0.01),
        "operation": "add",
      },
    ),
    # pseudo_inertia rebuilds from the default model: the trunk must not match link_inertia.
    "trunk_inertia": EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY_NAME,)),
        "alpha_range": (-0.1, 0.1),
        "t_range": (-0.05, 0.05),
      },
    ),
    "link_inertia": EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(f"(?!{BASE_BODY_NAME}$).*",)),
        "alpha_range": (-0.1, 0.1),
        "d1_range": (-0.1, 0.1),
        "d2_range": (-0.15, 0.15),
        "d3_range": (-0.15, 0.15),
        "t_range": (-0.025, 0.025),
      },
    ),
    "pd_gains": EventTermCfg(
      mode="startup",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (0.9, 1.1),
        "kd_range": (0.9, 1.1),
        "operation": "scale",
      },
    ),
    "effort_limits": EventTermCfg(
      mode="startup",
      func=dr.effort_limits,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "effort_limit_range": (0.8, 1.0),
        "operation": "scale",
      },
    ),
    "mirror_left_to_right": EventTermCfg(
      mode="startup",
      func=mirror_left_to_right,
      params={"flip_sign_joint_names": FLIP_SIGN_JOINT_NAMES},
    ),
  }
