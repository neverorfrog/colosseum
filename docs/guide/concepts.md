# Concepts

Colosseum tasks are [mjlab](https://github.com/mujocolab/mjlab) manager-based environments. This
page covers what you need to change or add a task; mjlab's own documentation covers the managers,
entities, sensors and terrain in full.

## Terms

An MDP is a set of **terms**, each a function plus its parameters, grouped by manager:
observations, actions, rewards, terminations, events, commands, curricula and metrics.

```python
rewards = {
  "track_lin_vel_x": RewardTermCfg(
    func=track_lin_vel_axis_filtered,
    weight=3.0,
    params={"command_name": "twist", "std": 1.0, "axis": 0},
  ),
}
```

Names in a term's `SceneEntityCfg` (`SceneEntityCfg("robot", body_names=".*_foot")`) are resolved
to MuJoCo indices once, when the environment is built; at runtime the term only does tensor
operations on `env.scene["robot"].data` with those indices:

```python
def my_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  return robot.data.body_link_pos_w[:, asset_cfg.body_ids, 2].mean(dim=1)
```

Terms shared between tasks live in `src/colosseum/mdp/`; a task family's own terms in
`src/colosseum/tasks/<family>/mdp/`.

## Anatomy of a task

One folder per robot variant, e.g. `src/colosseum/tasks/locomotion/config/t2/`:

| File | Holds |
|---|---|
| `observation_cfg.py` | Observation groups: policy and critic (and AMP state, for `AmpPPO`) |
| `cat_cfg.py` | Commands, actions and terminations |
| `reward_cfg.py`, `curriculum_cfg.py`, `event_cfg.py`, `metric_cfg.py` | The remaining managers; events include resets and domain randomization |
| `algo_cfg.py` | The algorithm and its settings |
| `t2_locomotion_cfg.py` | Scene and simulation, the env config assembled for train and play, the task registration |

A task registers itself by name; every module under `src/colosseum/tasks/` is imported at
startup, so a new task needs no other wiring:

```python
@register_task("t2-locomotion")
@dataclass(frozen=True)
class T2VelocityTask(TaskConfig):
  @property
  def train_env_cfg(self): ...
  @property
  def play_env_cfg(self): ...
  @property
  def algo_cfg(self): ...
```

## Environment and rates

Physics runs at 200 Hz (`timestep=0.005`) and the policy at 50 Hz (`decimation=4`).
`ColosseumEnvCfg` extends mjlab's env config with `action_clip` (bound in rad on each joint's
target offset), `raw_action_clip` (bound on the raw policy output) and `viz_callbacks`.

## Algorithms

`src/colosseum/algorithm/`: `PPO`, `AmpPPO` (adds an AMP discriminator over motion sets) and
`SuperMimic` (world model + BPTT motion tracking). A task's
`algo_cfg` names its class as `target="colosseum.algorithm.ppo:PPO"`.

## Robots

`src/colosseum/robots/t1/` and `t2/`: the MuJoCo XMLs, `constants.py` (`get_robot_cfg()`, joint
names, default pose), `actuators.py` (motor parameters and delays), `collisions.py` and
`sensors.py`, and `mdp/symmetry.py` (the left/right mirror used for symmetry augmentation).
