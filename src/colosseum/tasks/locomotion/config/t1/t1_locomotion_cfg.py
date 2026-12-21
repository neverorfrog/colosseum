from dataclasses import dataclass, field

from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import flat, perlin_noise
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.nan_guard import NanGuardCfg
from mjlab.viewer import ViewerConfig

from colosseum.config.types.task import TaskConfig, register_task
from colosseum.tasks.locomotion.evaluation import EvaluationCfg
from colosseum.envs.colosseum_env import ColosseumEnvCfg
from colosseum.robots.t1.constants import (
  BASE_BODY_NAME,
  get_robot_cfg,
)
from colosseum.robots.t1.sensors import (
  BASE_HEIGHT_SCAN,
  FEET_GROUND_CONTACT_SENSOR,
  FOOT_HEIGHT_SCAN,
)
from colosseum.tasks.locomotion.showcase import record_locomotion_showcase

from .algo_cfg import booster_t1_ppo_cfg
from .cat_cfg import ACTION_CLIP_RAD, actions, commands, terminations
from .curriculum_cfg import curriculum
from .event_cfg import events
from .metric_cfg import metrics
from .observation_cfg import observations
from .reward_cfg import rewards


def scene_cfg(play: bool = False) -> SceneCfg:
  terrain_generator = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=2,
    curriculum=not play,
    sub_terrains={
      "flat": flat(proportion=0.3),
      "bumps": perlin_noise(
        proportion=0.7,
        height_range=(0.0, 0.1),
        scale=20.0,
        border_width=0.0,
      ),
    },
    add_lights=True,
  )
  if play:  # a small fixed grid of every terrain level
    terrain_generator.num_cols = 5
    terrain_generator.num_rows = 5
    terrain_generator.border_width = 10.0
  return SceneCfg(
    terrain=TerrainEntityCfg(
      terrain_type="generator",
      terrain_generator=terrain_generator,
      max_init_terrain_level=0,
    ),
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
    # Per-world contact allocation. The bumpy terrain is a heightfield and
    # the generator sets no seed, so mjlab draws a fresh terrain every run
    # (terrain_generator.py:169) and the reference contact count varies with the
    # draw: over 24 seeds it ranged 0-60 (mean 40.5), all of it foot-box against
    # hfield. At 45 the initial put_data check rejected 11 of those 24 seeds, so
    # a launch was roughly a coin flip. 96 clears the worst draw with headroom
    # and is the largest value that still fits at 1024 envs on a 12 GB card
    # (128 and mjlab's 192/env heuristic both OOM in warp's EPA scratch buffer).
    nconmax=96,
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


def booster_t1_velocity_env_cfg(play: bool = False) -> ColosseumEnvCfg:
  return ColosseumEnvCfg(
    scene=scene_cfg(play),
    observations=observations(play),
    actions=actions(play),
    action_clip=ACTION_CLIP_RAD,  # rad bound on target deviation
    commands=commands(play),
    events=events(play),
    rewards=rewards,
    terminations=terminations,
    curriculum={} if play else curriculum,
    metrics=metrics,
    viewer=viewer_cfg(),
    sim=sim_cfg(),
    decimation=4,
    episode_length_s=int(1e9) if play else 30.0,
  )


@register_task("t1-locomotion")
@dataclass(frozen=True)
class T1VelocityTask(TaskConfig):
  name: str = "t1-locomotion"
  env: ColosseumEnvCfg = field(default_factory=booster_t1_velocity_env_cfg)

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
    return booster_t1_velocity_env_cfg(play=True)

  @property
  def algo_cfg(self):
    return booster_t1_ppo_cfg()
