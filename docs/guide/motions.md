# Motions

AMP and tracking tasks train on motion clips in `motions/`, which you build from the raw
[datasets](setup.md#datasets) with `./setup.sh --retarget` (the `retarget` environment).

A motion set is a list of mocap clips in `src/colosseum/tools/retarget/sets/<set>.yaml`,
independent of any task. Retarget, track, record:

```bash
pixi run retarget --robot t2 --set bones                                       # -> retargeted/bones/
pixi run train task:t2-tracking --task.motion-set bones                        # a tracker on them
pixi run record --checkpoint logs/t2-tracking/<run>/checkpoints/final.pt       # -> tracked/bones/
```

Every step also takes one clip, `--set bones/<clip>` (`--task.motion-set bones/<clip>` for
training): `record` then writes only that clip into `tracked/bones/`. `record` reads the set
from the run's config; `--set` records another one with the same tracker.

An AMP task selects its clips in a `motions.yaml` next to its config: the robot, one stage, then
sets or single clips, from any set. A selected clip that isn't built raises an error naming
it, when that task's algorithm or env is built; the other tasks are unaffected. The
algorithm and the reset event take the file's path (`MOTIONS` in `algo_cfg.py`).

```yaml
robot: t1
stage: tracked              # or retargeted
motions:
  - bones/Loop_Forward_Walk_001__A017
  - bones/jog_forward_loop_001__A033
  - salsa                   # a whole set
```

## Sets

```yaml
clips:
  - name: walk_forward
    source: bones-seed/soma_uniform/bvh/220714/walk_forward_loop_001__A025.bvh
  - name: run_subject4
    source: lafan/raw/run2_subject4.bvh
    start_s: 116
    end_s: 124
    height_m: 1.8331        # optional source preparation settings
    filter_cutoff_hz: 0
process:                    # process_motions.ProcessConfig overrides, OmniRetarget only
  filter_cutoff_hz: 8
```

A set lists every clip that may be retargeted, for any robot; which ones a task trains on is
its `motions.yaml`. Source paths are relative to `data/`; clip names must be unique within a set. `include:
[other_set]` puts another set's clips first. Omitting both `start_s` and `end_s` uses the
whole clip; intervals are `[start, end)` in seconds. BONES-SEED takes are always used whole.

## Retargeters

The retargeter follows from each clip's source:

| Sources | Retargeter | After solving |
|---|---|---|
| BONES-SEED native SOMA BVHs | SOMA Retargeter (`booster_t2` registration, bundled `booster_t1`) | T2: OSQP ground correction; T1: `level_floor`; resampled to 50 Hz, nothing else |
| LAFAN, Xsens MVNX (T2 only) | holosoma OmniRetarget | `process_motions`: 50 Hz, low-pass, foot/floor leveling, spike repair |

LAFAN preparation computes BVH forward kinematics, converts centimetres/Y-up to
metres/Z-up, maps joints to SMPL-X's 22-joint order, and resamples to 30 Hz for
OmniRetarget. `height_m` overrides the standing-height estimate, which sets the
retargeted speed and stride length.

The holosoma cascaded retargeter (GMR, `tools/retarget/holosoma/`) is an alternative for
BONES-SEED clips; it writes to a separate `--output-set`:
`pixi run -e retarget python -m colosseum.tools.retarget.holosoma.pipeline --set bones --output-set bones-holosoma`.

## Recording

`record` plays the tracker once through each clip, deterministically from its first frame,
and saves the simulated robot in the same format as the retargeted clips. The result is
physically consistent (no foot sliding or floating) and close to the human motion. A fall
drops the last second before it; a clip with less than 3 s left is not written. Tracking
runs are ordinary training runs (`--learning-steps`, `--task.num-envs`, W&B), so the set's
tracker settings are command-line flags. Any tracking task works as the tracker:
`t2-tracking` (PPO) or `t2-tracking-supermimic` (SuperMimic), both with `--task.motion-set`
and `--task.motion-stage`.

## Files

| Location | Contents |
|---|---|
| `src/colosseum/tools/retarget/sets/<set>.yaml` | The set's clips |
| `tasks/<task>/config/<variant>/motions.yaml` | The clips an AMP task trains on |
| `motions/<robot>/retargeted/<set>/` | 50 Hz reference clips and their provenance json |
| `motions/<robot>/tracked/<set>/` | `record` output |

`retarget` redoes a clip only when its source, crop or processing settings change; code
changes never invalidate finished clips.

## Viewing

`pixi run inspect --robot t2 --set bones` plays a set's retargeted clips over their mocap
skeleton; `--stage tracked` plays its tracked clips over the retargeted clip of the same name.
It runs in the browser (`http://localhost:8080`, forward the port when remote) with set and
clip dropdowns, pause and speed controls. `--clip <name> --video /tmp/clip.mp4` exports one clip.
