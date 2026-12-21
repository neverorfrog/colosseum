# Deployment

Colosseum stops at the exported model; C++ code on the robot (or in a sim-to-sim harness)
runs it. What crosses that boundary is an ONNX graph and its manifest.

## What an export contains

Every registered model (see [the model registry](training.md#the-model-registry)) has, in
`models/<task>/<name>/`:

| File | Contents |
|---|---|
| `<task>_<algo>_<name>.onnx` | One float32 input `obs` of shape `[1, frames, frame_dim]`: the observation history, oldest frame first. Outputs `actions`, then one `<skill>_goal` per frozen skill that takes a goal |
| `<task>_<algo>_<name>.manifest.yaml` | The interface: graph I/O, the frame's terms in order and the history length, per-joint actuator parameters (kp, kd, armature, friction, effort limit, default position, action scale), the policy period and action clips, the command and sensor parameters the runtime must reproduce, and a fingerprint |
| `.pt`, `config.yaml`, `diff.patch` | Checkpoint, training config and uncommitted diff, to reproduce the run |

The export replays random observations through the PyTorch policy and the ONNX graph and fails
if they differ. The runtime should check the manifest at load time and refuse a mismatched
layout, so a stale deployment fails at launch instead of feeding the policy wrong inputs.

## Getting a model to the robot

Copy one version into a deploy checkout and select it there (see below).

Export/import copies the ONNX written beside the checkpoint during training and
the run's `manifest.yaml` unchanged. Both are required; runs without them must be
retrained.
After a failed remote import, retry the downloaded checkpoint with
`pixi run import-run --checkpoint logs/<task>/<run>/checkpoints/model_<step>.pt --task <task> --name <name>`.
The run's `config.yaml` is required too: it names the algorithm the run was trained with.

## Exporting to a deploy checkout

Any deploy code that reads the manifest loads a policy the same way: the file
`$SPQR_MODEL_PATH/rl/<robot>/<file>` (with `<file>.manifest.yaml` beside it), where `<file>`
is `models.yaml[<robot>][<slot>]` and `models.yaml` is found by name under `$SPQR_CONFIG_ROOT`.
Pass the checkout's two paths and the slot to select:

```bash
pixi run python -m colosseum.scripts.deploy.export_policy --policy t1-locomotion --version oct27 \
  --model-path <checkout>/models --config-root <checkout>/config --slot Locomotion
```

This copies the graph and manifest to `<model-path>/rl/t1/t1-locomotion/oct27/` and sets
`t1.Locomotion` in the checkout's `models.yaml`; it fails before copying if there is not exactly
one `models.yaml` under `--config-root`. Without `--config-root`/`--slot` it only copies.
`export_onnx` and `import-run` take the same three options.

## Before deploying

- Play the policy with `--agent onnx` on the exported file (see [Evaluate](training.md#evaluate)).
- Test it sim-to-sim in the runtime before running it on hardware.
