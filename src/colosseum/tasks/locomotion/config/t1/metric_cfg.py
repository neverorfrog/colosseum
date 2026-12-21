from mjlab.managers import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from colosseum.mdp.metrics import (
  ang_vel_error,
  base_tilt,
  cmd_ang_vel_yaw,
  cmd_lin_vel_x,
  cmd_lin_vel_y,
  feet_air_time,
  feet_clearance,
  feet_contact_force,
  forward_velocity,
  joint_jerk,
  joint_pos_limits_violation,
  joint_torque,
  joint_vibration,
  lin_vel_error,
  root_height,
)
from colosseum.tasks.locomotion.mdp.metrics import action_peak

# Joint name patterns per group (mirrors the T1 actuator groupings).
JOINT_GROUPS = {
  "ankle": (".*Ankle.*",),
  "knee": (".*Knee.*",),
  "hip": (".*Hip.*",),
  "waist": ("Waist",),
  "arms": (".*Shoulder.*", ".*Elbow.*"),
  "head": ("AAHead_yaw", "Head_pitch"),
}

# Diagnostic-only metrics (no weight, no gradient). Logged to wandb under
# Episode_Metrics/* as per-episode means in physical units, so the gait can be
# read straight off the plots alongside the Episode_Reward/* curves.
metrics = {
  # ---- Posture / balance ----
  "root_height": MetricsTermCfg(func=root_height),
  "base_tilt": MetricsTermCfg(func=base_tilt),
  # ---- Velocity tracking (physical units) ----
  "cmd_lin_vel_x": MetricsTermCfg(
    func=cmd_lin_vel_x, params={"command_name": "twist"}
  ),
  "cmd_lin_vel_y": MetricsTermCfg(
    func=cmd_lin_vel_y, params={"command_name": "twist"}
  ),
  "cmd_ang_vel_yaw": MetricsTermCfg(
    func=cmd_ang_vel_yaw, params={"command_name": "twist"}
  ),
  "forward_velocity": MetricsTermCfg(func=forward_velocity),
  "lin_vel_error": MetricsTermCfg(func=lin_vel_error, params={"command_name": "twist"}),
  "ang_vel_error": MetricsTermCfg(func=ang_vel_error, params={"command_name": "twist"}),
  # ---- Gait / foot kinematics ----
  "feet_air_time": MetricsTermCfg(
    func=feet_air_time, params={"sensor_name": "feet_ground_contact"}
  ),
  "feet_clearance": MetricsTermCfg(
    func=feet_clearance, params={"height_sensor_name": "foot_height_scan"}
  ),
  "feet_contact_force": MetricsTermCfg(
    func=feet_contact_force, params={"sensor_name": "feet_ground_contact"}
  ),
  # ---- Action magnitude (clip diagnostic; baseline for the kick) ----
  # Deployment-relevant peak of the *deterministic policy mean* (use_policy_mean:
  # reads env.policy_action_mean PPO stashes each step), not the sampled action
  # whose running max carries a ~3.8*sigma exploration pedestal the robot never
  # sees. "raw" = max_j |mean_j| (normalized output); "rad" = max_j
  # |scale_j * mean_j| (target deviation from default, radians; sizes the clip).
  "action_peak_raw": MetricsTermCfg(
    func=action_peak, reduce="last", params={"scaled": False, "use_policy_mean": True}
  ),
  "action_peak_rad": MetricsTermCfg(
    func=action_peak, reduce="last", params={"scaled": True, "use_policy_mean": True}
  ),
  # Sampled reference (exploration-inflated): the gap to action_peak_raw is the
  # pedestal, and confirms the mean version is reading the deterministic policy.
  "action_peak_raw_sampled": MetricsTermCfg(
    func=action_peak, reduce="last", params={"scaled": False, "use_policy_mean": False}
  ),
}

# Per-group deterministic-mean peak: which joint group's *deployed* target drives
# the aggregate past the saturation line (raw=4). "head" is excluded from the
# joint_pos action term.
for _group, _patterns in JOINT_GROUPS.items():
  if _group == "head":
    continue
  metrics[f"action_peak_raw/{_group}"] = MetricsTermCfg(
    func=action_peak,
    reduce="last",
    params={"scaled": False, "use_policy_mean": True, "joint_names": _patterns},
  )

# ---- Per-group effort: vibration (mean |joint acc|), jerk (mean |d acc / dt|),
#      and torque (mean |actuator force|) ----
for _group, _patterns in JOINT_GROUPS.items():
  metrics[f"joint_vibration/{_group}"] = MetricsTermCfg(
    func=joint_vibration,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_patterns)},
  )
  metrics[f"joint_jerk/{_group}"] = MetricsTermCfg(
    func=joint_jerk,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_patterns)},
  )
  metrics[f"joint_torque/{_group}"] = MetricsTermCfg(
    func=joint_torque,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_patterns)},
  )
  metrics[f"joint_pos_limits/{_group}"] = MetricsTermCfg(
    func=joint_pos_limits_violation,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_patterns)},
  )
