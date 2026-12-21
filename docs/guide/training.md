# Training

## Tasks

| Task | What it learns |
|---|---|
| `t1-locomotion`, `t2-locomotion` | Velocity tracking |
| `t1-tracking`, `t2-tracking`, `t2-tracking-supermimic` | [Motion tracking](tracking.md) (PPO, or SuperMimic) |

## Train

```bash
pixi run train task:t2-locomotion
```

| Flag | Effect |
|---|---|
| `--cuda 0` / `--cuda 0,1` | GPU(s); several GPUs launch `torchrun`, one process per GPU |
| `--task.env.scene.num-envs 4096` | Parallel environments per process |
| `--learning-steps N` | Total environment steps |
| `--checkpoint PATH` | Resume a run (weights and step counter) |
| `--warm-start PATH` | Start from a run's weights, step counter at 0 |
| `--model-name NAME` | Registry name of the result (default: the date, e.g. `nov11_1`) |
| `logger:disabled` | No W&B |

Runs write to `logs/<task>/<run>/`: config, git diff, `checkpoints/` (`latest.pt` points to the
newest) and the per-checkpoint ONNX.

## AMP

`AmpPPO` (`src/colosseum/algorithm/amp/`) adds an Adversarial Motion Prior to PPO: a
discriminator compares the policy's motion with reference clips and its score becomes a style
reward. No task here uses it; to add it to one of yours:

1. Select the reference clips in a `motions.yaml` ([Motions](motions.md)).
2. Add an `amp` observation group with the terms the discriminator sees: `joint_pos`,
   `joint_vel`, `projected_gravity`, `base_ang_vel`, `base_lin_vel`, `body_pos` or
   `foot_contact`.
3. Return an `AmpPpoConfig` from `algo_cfg`, with `amp_motions` (the yaml's path) and
   `amp_state_terms` (the group's terms, in order). Its fields are documented in
   `src/colosseum/config/types/algorithm.py`.
4. Optionally reset onto the clips with `reset_from_motion`
   (`src/colosseum/tasks/locomotion/mdp/events.py`).

## The model registry

When a run finishes, or on Ctrl+C, its last policy is saved (`final.pt` / `interrupted.pt`) and
exported to `models/<task>/<name>/` (`.pt`, `.onnx`, manifest, config, diff). It is registered in
`models/registry.yaml` as `<task>/<name>`; the task's deployed default (`default.onnx`) does not
change.

```bash
pixi run python -m colosseum.scripts.models list t2-locomotion
pixi run python -m colosseum.scripts.models set-default t2-locomotion nov8
pixi run remove-model t2-locomotion/nov11_1  # delete the model files and registry entry; keep training logs
```

After exporting, training prints the exact `remove-model` command for that model.
Ctrl+C also saves and exports multi-GPU runs; wait for the export to finish before closing the terminal.
The exported `.manifest.yaml` records `model.wandb_run_id` and `model.wandb_run_path`
(`entity/project/run-id`) when W&B is enabled, linking the model to its training run.

To register a checkpoint other than the last one:

```bash
pixi run python -m colosseum.scripts.deploy.export_onnx task:t2-locomotion \
    --checkpoint logs/t2-locomotion/<run>/checkpoints/model_<step>.pt --name v2
```

## Evaluate

```bash
pixi run play task:t2-locomotion --checkpoint logs/t2-locomotion/<run>/checkpoints/latest.pt
pixi run play task:t2-locomotion --checkpoint ... --viewer viser --num-envs 16    # browser viewer, port 8080
pixi run play task:t2-locomotion --agent onnx --onnx models/t2-locomotion/nov8/t2-locomotion_ppo_nov8.onnx
```

For live comparison of two checkpoints of the same task, both policies receive
the first robot's velocity command:

```bash
pixi run play task:t2-locomotion --checkpoint /path/to/first.pt \
  --ghost-checkpoint /path/to/second.pt --ghost-offset 0 2 0 --viewer viser
```

The cyan ghost runs in its own environment. `--ghost-offset` shifts its display
in world metres; omit it for an overlay. Identical commands specify the same
target body-frame velocity, but learned gait, tracking error and resets can
differ. Play loads the policy weights without training-only critic,
optimizer or AMP discriminator state.
Live ghost comparisons automatically show only the first environment's solid
robot and the comparison ghost in the browser viewer.

## Run on another machine

A run registers its model on the machine it ran on. Copy and register it here with
`pixi run import-run --remote <host> --root <colosseum there> --run <run> --task <task> --name <name>`.

## What to watch

| Metric | Meaning |
|---|---|
| `train/episode_return`, `train/episode_length` | Should rise; short episodes mean frequent terminations |
| `rewards/<term>` | Per-term episode sums: the task terms rise, penalties stay bounded |
| `terminations/<term>` | Why episodes end |
| `train/value_loss`, `train/surrogate_loss` | Spikes or oscillation point at instability or a too-high learning rate |
