# Colosseum

Reinforcement learning for humanoid robots on the Booster T1 and T2, built on
[mjlab](https://github.com/mujocolab/mjlab) (GPU-accelerated RL on MuJoCo Warp): velocity
locomotion, motion tracking (PPO and SuperMimic), motion retargeting, and PPO with an
Adversarial Motion Prior.

**Documentation:** https://neverorfrog.github.io/colosseum/

## Quickstart

Linux x86-64 and an NVIDIA driver for CUDA 13:

```bash
git clone https://github.com/neverorfrog/colosseum.git && cd colosseum
./setup.sh
pixi run train task:t2-locomotion
pixi run play task:t2-locomotion --checkpoint logs/t2-locomotion/<run>/checkpoints/latest.pt
```

[Motion tracking](docs/guide/tracking.md) goes from raw mocap to a tracking policy.

## Research

- *Learning Vision-Based Dribbling for Humanoid Soccer via Privileged Representation Learning*,
  Maiorana, Spagnoli, Bugli, Volpi, Affinita, Suriani, Nardi, Iocchi (RoboCup Symposium 2026)

## License

[Apache-2.0](LICENSE). Code and assets adapted from other projects, with their licenses, are
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Motion datasets are not included
and have their own terms.
