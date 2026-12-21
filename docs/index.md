# Colosseum

Reinforcement learning for humanoid robots on the Booster **T1** and **T2**, built on
[mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp, thousands of parallel environments
on one GPU). Policies are trained here and exported as ONNX for the C++ code that runs on the
robot.

## Quickstart

```bash
git clone https://github.com/neverorfrog/colosseum.git && cd colosseum
./setup.sh                                   # Pixi, submodules, environment
pixi run train task:t2-locomotion            # train; the result is registered in models/
pixi run play task:t2-locomotion --checkpoint logs/t2-locomotion/<run>/checkpoints/latest.pt
```

Setup needs Linux x86-64 and an NVIDIA driver for CUDA 13. Always run commands through `pixi run` from the repository root.

## Guide

| Page | For |
|---|---|
| [Setup](guide/setup.md) | Installation, datasets, environments |
| [Training](guide/training.md) | Tasks, training and evaluation, the model registry, multi-GPU, remote runs |
| [Motion tracking](guide/tracking.md) | From raw mocap to a tracking policy |
| [Motions](guide/motions.md) | Motion sets, retargeters and recording |
| [Deployment](guide/deployment.md) | What an exported policy contains and how it reaches the robot |
| [Concepts](guide/concepts.md) | How a task is put together, for writing or changing one |
