# Motion tracking

From raw mocap to a policy that tracks a clip on the robot. Every step starts from public
data and runs with the commands below.

## Setup

```bash
./setup.sh --retarget
```

## Quickstart: a walk on the T2

LAFAN1 downloads without a login (CC BY-NC-ND 4.0: do not share the clips you build from it).

```bash
# Raw data -> data/lafan/
pixi run -e datasets download --dataset lafan

# Retarget an 8 s walk -> motions/t2/retargeted/lafan/
pixi run retarget --robot t2 --set lafan/walk1_subject5_239_247

# Look at it over the mocap skeleton, in the browser
pixi run inspect --robot t2 --set lafan --clip walk1_subject5_239_247

# Train, play, evaluate
pixi run train task:t2-tracking --task.motion-set lafan/walk1_subject5_239_247
pixi run play task:t2-tracking --task.motion-set lafan/walk1_subject5_239_247 \
  --checkpoint logs/t2-tracking/<run>/checkpoints/latest.pt
pixi run evaluate task:t2-tracking --task.motion-set lafan/walk1_subject5_239_247 \
  --checkpoint logs/t2-tracking/<run>/checkpoints/latest.pt --output evaluations/walk
```

## Tasks

| Task | Algorithm | Default clip |
|---|---|---|
| `t2-tracking` | PPO | `salsa` (BONES-SEED) |
| `t2-tracking-supermimic` | SuperMimic | `salsa` (BONES-SEED) |
| `t1-tracking` | PPO | `bones/Loop_Forward_Walk_001__A017` (BONES-SEED) |

The default clips need BONES-SEED, which is gated ([Datasets](setup.md#datasets)):

```bash
pixi run -e datasets download --dataset bones-seed
pixi run retarget --robot t2 --set salsa
pixi run retarget --robot t1 --set bones/Loop_Forward_Walk_001__A017
```

On the T1 only BONES-SEED clips can be retargeted.

SuperMimic's networks are up to 2048 wide: it runs out of memory on a 6 GB GPU. Its number of
environments is `--task.num-envs` (the PPO tasks: `--task.env.scene.num-envs`).

`--task.motion-set` takes a set, or one clip of it as `<set>/<clip>`. With several clips,
adaptive sampling uses 0.2 s bins over all frames, so the hard parts of any clip are sampled
more, and an episode ends at the end of its clip.

## Your own clip

Add it to a set in `src/colosseum/tools/retarget/sets/` ([Motions](motions.md#sets)). To find
a BONES-SEED take's date folder, search the archive; `retarget` extracts the take itself:

```bash
tar tzf data/bones-seed/soma_uniform.tar.gz | grep <name>.bvh
```

## Tracked references

A tracker, recorded with `record`, gives the clip as the simulated robot performs it: a
reference the robot can physically follow, with the tracker's own error in it. Use it when
training stalls on parts of the kinematic clip, or as AMP reference data.

```bash
pixi run record --checkpoint logs/t2-tracking/<run>/checkpoints/latest.pt
pixi run inspect --robot t2 --stage tracked --set lafan
```

Then train on it with `--task.motion-stage tracked`.

## What is pinned

The environments (`pixi.lock`), the retargeter (`external/soma-retargeter`) and the LAFAN and
BONES-SEED downloads are pinned to exact versions. Training is seeded (`--seed`, default 0).
