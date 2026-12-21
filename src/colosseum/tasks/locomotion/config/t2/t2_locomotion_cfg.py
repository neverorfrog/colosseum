from dataclasses import dataclass, field

from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.nan_guard import NanGuardCfg
from mjlab.viewer import ViewerConfig

from colosseum.config.types.task import TaskConfig, register_task
from colosseum.tasks.locomotion.evaluation import EvaluationCfg
from colosseum.envs.colosseum_env import ColosseumEnvCfg
from colosseum.robots.t2.constants import (
  BASE_BODY_NAME,
  get_robot_cfg,
)
from colosseum.robots.t2.sensors import (
  BASE_HEIGHT_SCAN,
  FEET_GROUND_CONTACT_SENSOR,
  FOOT_HEIGHT_SCAN,
)
from colosseum.tasks.locomotion.showcase import record_locomotion_showcase

from .algo_cfg import booster_t2_ppo_cfg
from .cat_cfg import ACTION_CLIP_RAD, actions, commands, terminations
from .curriculum_cfg import curriculum
from .event_cfg import events
from .metric_cfg import metrics
from .observation_cfg import observations
from .reward_cfg import rewards


def scene_cfg(play: bool = False) -> SceneCfg:
  return SceneCfg(
    terrain=TerrainEntityCfg(),
    entities={"robot": get_robot_cfg()},
    sensors=(
      FEET_GROUND_CONTACT_SENSOR,
      FOOT_HEIGHT_SCAN,
      BASE_HEIGHT_SCAN,
    ),
    num_envs=1,
    extent=10.0,
    env_spacing=10.0,
  )


def viewer_cfg() -> ViewerConfig:
  return ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name=BASE_BODY_NAME,
    distance=3.0,
    elevation=-5.0,
    azimuth=90.0,
  )


def sim_cfg() -> SimulationCfg:
  return SimulationCfg(
    nconmax=45,
    njmax=1500,
    contact_sensor_maxmatch=500,
    mujoco=MujocoCfg(
      timestep=0.005,
      iterations=10,
      ls_iterations=20,
      ccd_iterations=500,
    ),
    nan_guard=NanGuardCfg(enabled=True),
  )


def booster_t2_velocity_env_cfg(play: bool = False) -> ColosseumEnvCfg:
  return ColosseumEnvCfg(
    scene=scene_cfg(play),
    observations=observations(play),
    actions=actions(play),
    commands=commands(play),
    events=events(play),
    rewards=rewards,
    terminations=terminations,
    curriculum={} if play else curriculum,
    metrics=metrics,
    viewer=viewer_cfg(),
    sim=sim_cfg(),
    decimation=4,
    action_clip=ACTION_CLIP_RAD,  # rad bound on target deviation
    episode_length_s=int(1e9) if play else 30.0,
  )


@register_task("t2-locomotion")
@dataclass(frozen=True)
class T2VelocityTask(TaskConfig):
  name: str = "t2-locomotion"
  env: ColosseumEnvCfg = field(default_factory=booster_t2_velocity_env_cfg)

  evaluation: EvaluationCfg = field(default_factory=EvaluationCfg)

  @property
  def showcase(self):
    return record_locomotion_showcase

  @property
  def evaluation_cases(self):
    return self.evaluation.cases(self)

  @property
  def train_env_cfg(self):
    return self.env

  @property
  def play_env_cfg(self):
    return booster_t2_velocity_env_cfg(play=True)

  @property
  def algo_cfg(self):
    return booster_t2_ppo_cfg()
