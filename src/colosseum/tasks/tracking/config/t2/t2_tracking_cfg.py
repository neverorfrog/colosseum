"""Booster T2 motion tracking (`t2-tracking`)."""

from dataclasses import dataclass, field
from typing import Literal

from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.nan_guard import NanGuardCfg
from mjlab.viewer import ViewerConfig

from colosseum.config.types.task import TaskConfig, register_task
from colosseum.envs.colosseum_env import ColosseumEnvCfg
from colosseum.robots.t2.constants import BASE_BODY_NAME, get_robot_cfg
from colosseum.robots.t2.sensors import SELF_COLLISION_SENSOR
from colosseum.robots.t2.sensors import FEET_GROUND_CONTACT_SENSOR
from colosseum.tasks.tracking.evaluation import EvaluationCfg
from colosseum.utils.motions import motion_files

from .algo_cfg import booster_t2_tracking_ppo_cfg
from .cat_cfg import actions, commands, terminations
from .event_cfg import events
from .observation_cfg import observations
from .reward_cfg import rewards


def scene_cfg() -> SceneCfg:
  return SceneCfg(
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities={"robot": get_robot_cfg(self_collision=True)},
    sensors=(SELF_COLLISION_SENSOR,),
    num_envs=4096,
  )


def viewer_cfg() -> ViewerConfig:
  return ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name=BASE_BODY_NAME,
    distance=2.8,
    fovy=55.0,
    elevation=-5.0,
    azimuth=120.0,
  )


def sim_cfg() -> SimulationCfg:
  return SimulationCfg(
    nconmax=45,
    njmax=1500,
    contact_sensor_maxmatch=500,
    mujoco=MujocoCfg(
      timestep=0.005, iterations=100, ls_iterations=50, ccd_iterations=500
    ),
    nan_guard=NanGuardCfg(enabled=True),
  )


def clips(motion_set: str, stage: str) -> str | list[str]:
  """The clip files of ``motion_set``; one clip as a path, as the evaluation cases read a
  single clip's length."""
  files = motion_files("t2", motion_set, stage)
  return files[0] if len(files) == 1 else files


def booster_t2_tracking_env_cfg(
  motion_file: str | list[str] | None = None, play: bool = False
) -> ColosseumEnvCfg:
  if motion_file is None:
    motion_file = clips("salsa", "retargeted")
  return ColosseumEnvCfg(
    scene=scene_cfg(),
    observations=observations(play),
    actions=actions(),
    commands=commands(motion_file, play),
    events=events(play),
    rewards=rewards,
    terminations=terminations,
    viewer=viewer_cfg(),
    sim=sim_cfg(),
    decimation=4,
    episode_length_s=int(1e9) if play else 10.0,
  )


@register_task("t2-tracking")
@dataclass(frozen=True)
class T2TrackingTask(TaskConfig):
  name: str = "t2-tracking"
  motion_set: str = "salsa"
  """Clips to track: a set of ``tools/retarget/sets`` or one clip of it (``set/clip``)."""
  motion_stage: Literal["retargeted", "tracked"] = "retargeted"
  env: ColosseumEnvCfg = field(default_factory=booster_t2_tracking_env_cfg)

  evaluation: EvaluationCfg = field(
    default_factory=lambda: EvaluationCfg(feet_sensor=FEET_GROUND_CONTACT_SENSOR)
  )

  @property
  def evaluation_cases(self):
    return self.evaluation.cases(self)

  @property
  def train_env_cfg(self):
    self.env.commands["motion"].motion_file = clips(self.motion_set, self.motion_stage)
    return self.env

  @property
  def play_env_cfg(self):
    return booster_t2_tracking_env_cfg(clips(self.motion_set, self.motion_stage), play=True)

  @property
  def algo_cfg(self):
    return booster_t2_tracking_ppo_cfg()
