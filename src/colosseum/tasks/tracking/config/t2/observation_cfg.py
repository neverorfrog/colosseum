"""Observations for t2-tracking.

No-state-estimation tracking actor (no anchor position, no base linear velocity) with
SuperMimic-style separated proprio history and strided future goal window:
- 10-frame proprioception history (projected gravity, IMU angular velocity, biased joint
  pos, joint vel, last action) with sensor noise and 0-3 step delays.
- 1-frame strided future goal window (10 frames spaced by 5 steps = 0.0..0.9 s at 50 Hz):
  joint targets [q_ref, qd_ref] and robot-relative future anchor orientations (rot6d),
  without stacking past copies of the future window.
Privileged critic adds global anchor pos, body poses, and base linear velocity.
"""

from mjlab.envs.mdp.observations import (
  builtin_sensor,
  joint_pos_rel,
  joint_vel_rel,
  last_action,
  projected_gravity,
)
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp import (
  motion_anchor_pos_b,
  robot_body_ori_b,
  robot_body_pos_b,
)
from mjlab.utils.noise import NoiseModelWithAdditiveBiasCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from colosseum.mdp.observations import base_mass_com_offset, geom_friction
from colosseum.robots.t2.constants import BASE_BODY_NAME, FOOT_GEOM_NAMES, JOINT_NAMES
from colosseum.tasks.tracking.mdp import (
  clip_id,
  clip_step,
  motion_anchor_ori_window_b,
  motion_command_window,
  rel_rpy,
)

HISTORY = 10
GOAL_NUM_FRAMES = 10
GOAL_STRIDE = 5
"""10 future reference frames spaced by 5 steps (0.1 s at 50 Hz): [t, t+5, ..., t+45]
covering 0.0..0.9 s ahead (SuperMimic's goal window layout)."""

_JOINTS = SceneEntityCfg("robot", joint_names=tuple(JOINT_NAMES), preserve_order=True)
_GOAL_PARAMS = {
  "command_name": "motion",
  "num_frames": GOAL_NUM_FRAMES,
  "stride": GOAL_STRIDE,
}

actor_terms: dict[str, ObservationTermCfg] = {
  "projected_gravity": ObservationTermCfg(
    func=projected_gravity,
    noise=Unoise(n_min=-0.05, n_max=0.05),
    history_length=HISTORY,
    delay_min_lag=0,
    delay_max_lag=2,
    delay_update_period=1500
  ),
  "base_ang_vel": ObservationTermCfg(
    func=builtin_sensor,
    params={"sensor_name": "robot/imu_ang_vel"},
    noise=NoiseModelWithAdditiveBiasCfg(
      noise_cfg=Unoise(n_min=-0.2, n_max=0.2),
      bias_noise_cfg=Unoise(n_min=-0.02, n_max=0.02, operation="abs"),
    ),
    history_length=HISTORY,
    delay_min_lag=0,
    delay_max_lag=2,
    delay_update_period=1500
  ),
  "joint_pos": ObservationTermCfg(
    func=joint_pos_rel,
    params={"asset_cfg": _JOINTS, "biased": True},
    noise=Unoise(n_min=-0.01, n_max=0.01),
    history_length=HISTORY,
    delay_min_lag=0,
    delay_max_lag=2,
    delay_update_period=1500
  ),
  "joint_vel": ObservationTermCfg(
    func=joint_vel_rel,
    params={"asset_cfg": _JOINTS},
    noise=Unoise(n_min=-0.5, n_max=0.5),
    history_length=HISTORY,
    delay_min_lag=0,
    delay_max_lag=2,
    delay_update_period=1500
  ),
  "actions": ObservationTermCfg(func=last_action, history_length=HISTORY),
  # Current-step future goal window (not stacked across past history -> 680 dims)
  "motion_command_window": ObservationTermCfg(
    func=motion_command_window,
    params=_GOAL_PARAMS,
  ),
  "motion_anchor_ori_window_b": ObservationTermCfg(
    func=motion_anchor_ori_window_b,
    params=_GOAL_PARAMS,
    noise=Unoise(n_min=-0.05, n_max=0.05),
  ),
}

critic_terms: dict[str, ObservationTermCfg] = {
  "motion_command_window": ObservationTermCfg(
    func=motion_command_window, params=_GOAL_PARAMS
  ),
  "motion_anchor_pos_b": ObservationTermCfg(
    func=motion_anchor_pos_b, params={"command_name": "motion"}
  ),
  "motion_anchor_ori_window_b": ObservationTermCfg(
    func=motion_anchor_ori_window_b, params=_GOAL_PARAMS
  ),
  "body_pos": ObservationTermCfg(
    func=robot_body_pos_b, params={"command_name": "motion"}
  ),
  "body_ori": ObservationTermCfg(
    func=robot_body_ori_b, params={"command_name": "motion"}
  ),
  "base_lin_vel": ObservationTermCfg(
    func=builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
  ),
  "base_ang_vel": ObservationTermCfg(
    func=builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
  ),
  "joint_pos": ObservationTermCfg(func=joint_pos_rel),
  "joint_vel": ObservationTermCfg(func=joint_vel_rel),
  "actions": ObservationTermCfg(func=last_action),
  "base_mass_com_offset": ObservationTermCfg(
    func=base_mass_com_offset,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY_NAME,))},
  ),
  "foot_friction": ObservationTermCfg(
    func=geom_friction,
    params={"asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_NAMES)},
  ),
}


def embedded_group() -> ObservationGroupCfg:
  """What the runtime sends the embedded export besides proprioception: lets
  ``play --agent onnx`` run that graph."""
  terms = {"clip_id": clip_id, "clip_step": clip_step, "rel_rpy": rel_rpy}
  return ObservationGroupCfg(
    terms={n: ObservationTermCfg(func=f) for n, f in terms.items()},
    concatenate_terms=True,
    enable_corruption=False,
  )


def observations(play: bool = False) -> dict[str, ObservationGroupCfg]:
  return ({"embedded": embedded_group()} if play else {}) | {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=not play,
      history_length=None,  # per-term history: 10 for proprio, 1 for goal window
      flatten_history_dim=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }
