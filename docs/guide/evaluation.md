# Evaluation

Every task explicitly declares an evaluation configuration in its task folder.
There is one command for running it:

```bash
pixi run evaluate task:t2-locomotion --list-cases

pixi run evaluate task:t2-locomotion \
  --checkpoint models/t2-locomotion/nov17_3/t2-locomotion_ppo_nov17_3.pt \
  --cases default stand stop --episodes 64 --num-envs 64 --seeds 0 1 2 \
  --output evaluations/walk
```

`--episodes` is the total per case, checkpoint, and seed. Omitting `--cases`
runs all cases declared by the task. `--episode-length-s` overrides the case
horizon. Existing output directories cannot be overwritten.

## Where to edit each procedure

The registered task configuration exposes a typed `evaluation` field and an
explicit `evaluation_cases` property. Related robot/algorithm variants share
family procedures, while keeping their own physics, observations, action layout,
reset implementations, and policy loaders.

| Task family | Definition under `src/colosseum/tasks/` | Cases and measurements |
| --- | --- | --- |
| Locomotion | `locomotion/evaluation.py` | Standing, fixed forward/lateral/turn commands, walk-to-stop, lateral velocity kicks; task tracking, posture, effort and gait metrics |
| Tracking | `tracking/evaluation.py` | Reference playback from frame zero without reset jitter; anchor position error and posture |

Defaults such as speeds, distances, durations, stage selections, event lists and
thresholds live in those local `EvaluationCfg` dataclasses. Override them from
the CLI without changing executable code, for example:

```bash
pixi run evaluate task:t2-locomotion \
  --checkpoint /path/to/checkpoint.pt --cases stop \
  --task.evaluation.stop-at-s 4 --task.evaluation.duration-s 12
```

All procedures copy their source config, disable curriculum and observation
corruption, and explicitly select the required reset/step events. Training
physics randomization and unscheduled disturbances are omitted by default.
Locomotion pushes occur only in named push cases. Resets still use seeded pose
variation where the task's reset config declares it. Observation and policy
architecture are retained so checkpoints can load under the task's current config.

To add or change a case, edit the family's local `EvaluationCfg.cases` method.
To customize one robot variant, override its `evaluation` defaults or
`evaluation_cases` property in that variant's task config. A task with no
explicit evaluation definition raises an error; it never silently evaluates
its training distribution. The small `colosseum.evaluation.prepare_env` helper only copies
configs and applies the requested common switches.

## Shared execution and results

`colosseum/evaluation/runner.py` only handles checkpoint loading, seeded episode
execution, metric aggregation, and optional recording. Task-specific scenario
and measurement definitions stay under `tasks/`.

Each parallel lane contributes its first complete episode per batch, including
early terminations. Additional batches run when needed. Short episodes do not
get extra weight. The metric manager applies each term's declared `mean`, `max`,
`sum`, or `last` reduction; summaries weight episodes equally. Undefined values
become JSON `null` and are omitted from means; `metric_episode_counts` exposes
the usable population per metric. Native diagnostic metrics retain their task
semantics.

The report keeps `terminated` and `truncated` separate and lists the task's
termination names. Termination is not automatically failure: some tasks finish
on success. The configured horizon is enforced even without a timeout term.

`results.json` contains summaries and individual trials. Each case/seed also
saves its effective environment config, and each candidate saves its policy
config. Errors fail the command and are recorded in the report.

Use `--checkpoints path/a.pt path/b.pt` to compare checkpoints. For another task,
add `--compare-task TASK --compare-checkpoint PATH`. Each candidate uses its own
task-local procedure; compare the saved conditions and metric meanings before
interpreting cross-task results. Shared seeds do not guarantee identical random
draws between different task implementations or episode lengths.

## Optional recording

Add `--record` to save MuJoCo models and compressed trajectories. Replay needs
no policy loading:

```bash
pixi run eval-replay --evaluation evaluations/walk \
  --candidates 0 0 --case stop --seed 0 --batch 0 --trial 0
```

For two recorded candidates, use `--candidates 0 1` for the solid/ghost overlay.
Terminal poses freeze; shorter recordings hold their final pose. Different
control timesteps are rejected. `--align-roots` changes display only.
`--viewer native` opens a MuJoCo window; the default browser viewer uses port
8080. `--video evaluations/walk/replay.mp4` exports video. Replay requires the
robot's free root first in the model; use the recording environment's MuJoCo
version for saved binary models.
