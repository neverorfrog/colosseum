"""Motion tracking evaluation: one playback of the clip from frame zero.

Every tracking task is judged the same way: the task's physics randomization (training
pushes removed), the same fall-only termination whatever the task trains with, and the
clip's own length. Cases: no pushes, and fixed-period pushes of two magnitudes.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.envs.mdp.rewards import action_acc_l2, action_rate_l2
from mjlab.envs.mdp.terminations import time_out
from mjlab.managers import EventTermCfg, MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactSensorCfg

from colosseum.evaluation import prepare_env
from colosseum.mdp.metrics import (
  base_tilt,
  foot_contact_agreement,
  foot_slip,
  joint_jerk,
  root_height,
)


def anchor_error(env):
  command = env.command_manager.get_term("motion")
  return (command.anchor_pos_w - command.robot_anchor_pos_w).norm(dim=-1)


def motion_error(env, name: str):
  """One of the motion command's own error metrics (root-relative body errors etc.).

  Recomputed here: on reset the command computes its metrics before refreshing the
  relative reference poses, so the first step would compare against a stale pose."""
  command = env.command_manager.get_term("motion")
  command._update_metrics()
  return command.metrics[name]


def joint_angle_error_deg(
  env,
  asset_cfg: SceneEntityCfg | None = None,
  reduce_joints: str = "mean",
):
  """Absolute joint-angle error ``|q - q_ref|`` in degrees.

  With ``asset_cfg=None``, scores all joints driven by the ``joint_pos`` action term
  (excluding held head/wrist joints). ``reduce_joints`` is ``"mean"`` or ``"max"``.
  """
  command = env.command_manager.get_term("motion")
  if asset_cfg is None:
    robot = env.scene["robot"]
    joint_ids = env.action_manager.get_term("joint_pos").target_ids
  else:
    robot = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
  err_deg = torch.rad2deg(
    (robot.data.joint_pos[:, joint_ids] - command.joint_pos[:, joint_ids]).abs()
  )
  if reduce_joints == "max":
    return err_deg.max(dim=-1).values
  return err_deg.mean(dim=-1)


def fallen(env, minimum_height: float, limit_angle: float):
  robot = env.scene["robot"]
  tilt = torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0))
  return (robot.data.root_link_pos_w[:, 2] < minimum_height) | (tilt > limit_angle)


@dataclass(frozen=True)
class EvaluationCfg:
  duration_s: float | None = None
  """None: the clip's length, so it plays exactly once."""
  push_speeds: tuple[float, ...] = (0.5, 1.0)
  """One case per value: root velocity kicks uniform in ±v (m/s) along x and y."""
  push_period_s: float = 2.5
  fall_height_m: float = 0.5
  fall_angle_rad: float = 1.0
  feet_sensor: ContactSensorCfg | None = None
  """Foot-ground contact sensor (primary: the two ankle-roll links); adds foot slip and
  contact agreement with the reference."""

  def cases(self, task, env_cfg=None):
    """``env_cfg``: the env to evaluate in; the task's training env by default."""
    cfg = prepare_env(env_cfg if env_cfg is not None else task.train_env_cfg)
    cfg.events.pop("push_robot", None)
    motion = cfg.commands["motion"]
    motion.sampling_mode = "start"
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.joint_position_range = (0.0, 0.0)
    if hasattr(motion, "home_start_prob"):  # start on the reference, as every task
      motion.home_start_prob = 0.0
    if hasattr(motion, "abort_prob"):  # the whole clip, as every task
      motion.abort_prob = 0.0
    if self.duration_s is not None:
      cfg.episode_length_s = self.duration_s
    else:  # last frame reached on the last step, before the command wraps to frame 0
      frames = np.load(motion.motion_file)["joint_pos"].shape[0]
      cfg.episode_length_s = (frames - 1) * cfg.sim.mujoco.timestep * cfg.decimation
    cfg.terminations = {
      "time_out": TerminationTermCfg(func=time_out, time_out=True),
      "fall": TerminationTermCfg(
        func=fallen,
        params={
          "minimum_height": self.fall_height_m,
          "limit_angle": self.fall_angle_rad,
        },
      ),
    }
    cfg.metrics.update(
      {
        "tracking/anchor_error_m": MetricsTermCfg(func=anchor_error),
        **{
          f"tracking/{name}": MetricsTermCfg(func=motion_error, params={"name": name})
          for name in ("error_body_pos", "error_body_rot", "error_joint_pos")
        },
        "tracking/joint_abs_err_deg": MetricsTermCfg(func=joint_angle_error_deg),
        "tracking/joint_max_err_deg": MetricsTermCfg(
          func=joint_angle_error_deg,
          params={"reduce_joints": "max"},
          reduce="max",
        ),
        "tracking/waist_abs_err_deg": MetricsTermCfg(
          func=joint_angle_error_deg,
          params={"asset_cfg": SceneEntityCfg("robot", joint_names=("(?i).*waist.*",))},
        ),
        "tracking/waist_max_err_deg": MetricsTermCfg(
          func=joint_angle_error_deg,
          params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=("(?i).*waist.*",)),
            "reduce_joints": "max",
          },
          reduce="max",
        ),
        "tracking/legs_abs_err_deg": MetricsTermCfg(
          func=joint_angle_error_deg,
          params={
            "asset_cfg": SceneEntityCfg(
              "robot", joint_names=("(?i).*(hip|knee|ankle).*",)
            )
          },
        ),
        "tracking/arms_abs_err_deg": MetricsTermCfg(
          func=joint_angle_error_deg,
          params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=("(?i).*(shoulder|elbow).*",))
          },
        ),
        "tracking/action_rate_l2": MetricsTermCfg(func=action_rate_l2),
        "tracking/action_acc_l2": MetricsTermCfg(func=action_acc_l2),
        "tracking/joint_jerk": MetricsTermCfg(
          func=joint_jerk,
          params={
            "asset_cfg": SceneEntityCfg(
              "robot", joint_names=("(?i).*(waist|hip|knee|ankle|shoulder|elbow).*",)
            )
          },
        ),
        "base_tilt": MetricsTermCfg(func=base_tilt),
        "root_height": MetricsTermCfg(func=root_height),
      }
    )
    if self.feet_sensor is not None:
      cfg.scene.sensors = (*cfg.scene.sensors, self.feet_sensor)
      name = self.feet_sensor.name
      feet = SceneEntityCfg("robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))
      cfg.metrics["tracking/foot_slip_m_s"] = MetricsTermCfg(
        func=foot_slip, params={"sensor_name": name, "asset_cfg": feet}
      )
      cfg.metrics["tracking/foot_contact_agreement"] = MetricsTermCfg(
        func=foot_contact_agreement, params={"sensor_name": name}
      )
    cases = {"nominal": cfg}
    for speed in self.push_speeds:
      pushed = deepcopy(cfg)
      pushed.events["eval_push"] = EventTermCfg(
        func=push_by_setting_velocity,
        mode="interval",
        interval_range_s=(self.push_period_s, self.push_period_s),
        params={"velocity_range": {"x": (-speed, speed), "y": (-speed, speed)}},
      )
      cases[f"push_{speed}"] = pushed
    return cases
