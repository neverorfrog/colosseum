"""Booster T2 SuperMimic tracking task (``t2-tracking-supermimic``).

First-class Colosseum task runnable directly via ``pixi run train`` and ``pixi run play``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

from mjlab.entity import EntityCfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg

from colosseum.config.types.algorithm import SuperMimicConfig
from colosseum.config.types.task import TaskConfig, register_task
from colosseum.envs.colosseum_env import ColosseumEnvCfg
from colosseum.robots.t2.actuators import MEASURED_LAG
from colosseum.robots.t2.constants import get_robot_cfg
from colosseum.robots.t2.sensors import FEET_GROUND_CONTACT_SENSOR
from colosseum.tasks.tracking.evaluation import EvaluationCfg
from colosseum.utils.motions import motion_files

from ..t2.observation_cfg import embedded_group
from ..t2.t2_tracking_cfg import booster_t2_tracking_env_cfg, sim_cfg, viewer_cfg
from .algo_cfg import booster_t2_supermimic_cfg
from .cat_cfg import actions, commands, terminations
from .event_cfg import events
from .observation_cfg import observations
from .reward_cfg import rewards


DECIMATION = 4


def lag_ranges(
  mode: Literal["zero", "measured", "uniform"],
  offsets: tuple[int, int],
  cap: int,
) -> dict[str, tuple[int, int]]:
  """Command lag range (physics steps) per delay group: none, the measured one, or
  measured + ``offsets``, clamped to [0, cap]."""
  if mode == "zero":
    return {group: (0, 0) for group in MEASURED_LAG}
  lo, hi = offsets if mode == "uniform" else (0, 0)
  return {
    group: (min(max(lag + lo, 0), cap), min(max(lag + hi, 0), cap))
    for group, lag in MEASURED_LAG.items()
  }


def _with_lag_ranges(
  robot_cfg: EntityCfg, ranges: dict[str, tuple[int, int]]
) -> EntityCfg:
  acts = tuple(
    replace(act, delay_min_lag=lo, delay_max_lag=hi)
    for act in robot_cfg.articulation.actuators
    for lo, hi in [ranges[act.delay_group]]
  )
  return replace(
    robot_cfg, articulation=replace(robot_cfg.articulation, actuators=acts)
  )


def scene_cfg(
  num_envs: int = 2048, lag: dict[str, tuple[int, int]] | None = None
) -> SceneCfg:
  # None: no lag (the robot's default 0-8 steps is beyond what the world model covers).
  robot = _with_lag_ranges(
    get_robot_cfg(self_collision=True), lag or lag_ranges("zero", (0, 0), 0)
  )
  return SceneCfg(
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities={"robot": robot},
    num_envs=num_envs,
  )


def booster_t2_supermimic_env_cfg(
  motion_file: str | list[str],
  *,
  num_envs: int = 2048,
  play: bool = False,
  lag: dict[str, tuple[int, int]] | None = None,
  sampling_mode: Literal["adaptive", "uniform", "start", "external"] | None = None,
) -> ColosseumEnvCfg:
  return ColosseumEnvCfg(
    scene=scene_cfg(num_envs=num_envs, lag=lag),
    observations=observations() | ({"embedded": embedded_group()} if play else {}),
    actions=actions(),
    commands=commands(motion_file, play=play, sampling_mode=sampling_mode),
    events=events(play),
    rewards=rewards,
    terminations=terminations,
    viewer=viewer_cfg(),
    sim=sim_cfg(),
    decimation=DECIMATION,
    episode_length_s=int(1e9) if play else 10.0,
  )


@register_task("t2-tracking-supermimic")
@dataclass(frozen=True)
class T2TrackingSuperMimicTask(TaskConfig):
  name: str = "t2-tracking-supermimic"
  num_envs: int = 2048
  motion_set: str = "salsa"
  """Clips to track: a set of ``tools/retarget/sets`` or one clip of it (``set/clip``);
  default salsa, the clip the evaluation cases compare on."""
  motion_stage: Literal["retargeted", "tracked"] = "retargeted"
  actuator_lag: Literal["zero", "measured", "uniform"] = "uniform"
  """Command lag: none, the T2's measured one, or random per episode
  in measured + ``lag_offsets``."""
  lag_offsets: tuple[int, int] = (-1, 1)
  """Physics steps around the measured lag, for ``uniform``."""
  lag_cap: int | None = None
  """Largest lag (physics steps); None: decimation - 1, the longest one the world
  model's previous-action input covers."""
  algo: SuperMimicConfig = field(default_factory=booster_t2_supermimic_cfg)
  evaluation: EvaluationCfg = field(
    default_factory=lambda: EvaluationCfg(feet_sensor=FEET_GROUND_CONTACT_SENSOR)
  )

  @property
  def lag_ranges(self) -> dict[str, tuple[int, int]]:
    max_cap = DECIMATION - 1 if self.algo.dynamics_prev_action else 0
    cap = max_cap if self.lag_cap is None else self.lag_cap
    if cap > max_cap and self.actuator_lag != "zero":
      raise ValueError(
        f"lag_cap={cap}: the world model covers lags up to {max_cap} physics steps"
      )
    return lag_ranges(self.actuator_lag, self.lag_offsets, cap)

  @property
  def _motion_file(self) -> str | list[str]:
    # One clip as a path: the evaluation cases read a single clip's length.
    files = motion_files("t2", self.motion_set, self.motion_stage)
    return files[0] if len(files) == 1 else files

  @property
  def train_env_cfg(self) -> ColosseumEnvCfg:
    return booster_t2_supermimic_env_cfg(
      self._motion_file,
      num_envs=self.num_envs,
      play=False,
      lag=self.lag_ranges,
    )

  @property
  def play_env_cfg(self) -> ColosseumEnvCfg:
    return booster_t2_supermimic_env_cfg(
      self._motion_file,
      num_envs=1,
      play=True,
      lag=self.lag_ranges,
    )

  @property
  def evaluation_cases(self):
    """t2-tracking's cases in t2-tracking's physics (scene with actuator delay, DR,
    no UAN)."""
    ppo = booster_t2_tracking_env_cfg(self._motion_file)
    env = replace(self.train_env_cfg, scene=ppo.scene, events=ppo.events, actions=actions())
    return self.evaluation.cases(self, env)

  @property
  def algo_cfg(self) -> SuperMimicConfig:
    return self.algo

  @classmethod
  def reconstruct_from_dict(cls, data: dict) -> T2TrackingSuperMimicTask:
    """The task a run's ``config.yaml`` saved."""
    data = dict(data)
    algo = SuperMimicConfig.reconstruct_from_dict(data.pop("algo"))
    evaluation = EvaluationCfg(**data.pop("evaluation"))
    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    return cls(**fields, algo=algo, evaluation=evaluation)
