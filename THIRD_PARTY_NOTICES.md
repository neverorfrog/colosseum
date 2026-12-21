# Third-party notices

Colosseum is released under the [Apache License 2.0](LICENSE). It contains code and assets
adapted from the projects below, each modified for Colosseum. Files
ported from another repository say so at the top. The license texts other than Apache-2.0 are in [`licenses/`](licenses/).

| Project | License | Used in |
|---|---|---|
| [SuperMimic](https://github.com/HybridRobotics/supermimic) (HybridRobotics) | Apache-2.0 | `src/colosseum/algorithm/supermimic/`, `src/colosseum/tasks/tracking/config/t2_supermimic/` |
| [holosoma](https://github.com/amazon-far/holosoma), Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved. | Apache-2.0 | `src/colosseum/tools/retarget/omniretarget/` (OmniRetarget), `src/colosseum/tools/retarget/holosoma/`, `src/colosseum/tools/retarget/qc.py`, parts of `src/colosseum/algorithm/` and `src/colosseum/utils/torch.py` |
| [GMR](https://github.com/YanjieZe/GMR), Copyright 2025 Yanjieze | [MIT](licenses/GMR.txt) | `src/colosseum/tools/retarget/holosoma/gmr.py` (through holosoma) |
| [mink](https://github.com/kevinzakka/mink), Kevin Zakka | Apache-2.0 | `_CollisionLimit` in `src/colosseum/tools/retarget/holosoma/gmr.py` |
| [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES | Apache-2.0 | `src/colosseum/robots/t2/retarget/soma/` (configurations for the T2) |
| [mjlab](https://github.com/mujocolab/mjlab), Copyright 2025, The mjlab Developers | Apache-2.0 | Task configurations and terms in `src/colosseum/tasks/` and `src/colosseum/mdp/` |
| [mjlab_playground](https://github.com/mujocolab/mjlab_playground) | Apache-2.0 | Self-collision geoms in `src/colosseum/robots/t1/xmls/t1.xml` |
| [ggldnl/mjlab](https://github.com/ggldnl/mjlab) | Apache-2.0 | `src/colosseum/scripts/download/lafan.py` |
| [rsl_rl](https://github.com/leggedrobotics/rsl_rl), Copyright (c) ETH Zurich, NVIDIA CORPORATION & AFFILIATES | [BSD-3-Clause](licenses/rsl_rl.txt) | Parts of `src/colosseum/algorithm/ppo/` and `src/colosseum/algorithm/normalization.py` |
| [booster_assets](https://github.com/BoosterRobotics/booster_assets), Copyright (c) 2025, BoosterRobotics | [BSD-3-Clause](licenses/booster_assets.txt) | Robot models and meshes in `src/colosseum/robots/*/xmls/`; the T2 `trunk.STL` and `head_pitch_link.STL` are reworked in Blender |
| [booster_gym](https://github.com/BoosterRobotics/booster_gym), [booster_train](https://github.com/BoosterRobotics/booster_train), [booster_deploy](https://github.com/BoosterRobotics/booster_deploy), Copyright 2024-2025 Booster Robotics Technology Co., Ltd | Apache-2.0 | Reward terms in `src/colosseum/tasks/locomotion/mdp/rewards.py`, motor model and gains in `src/colosseum/robots/` |

## Motion data

No motion data is distributed with Colosseum. `src/colosseum/scripts/download/` fetches each
dataset from its owner, under the owner's license: LAFAN1 (CC BY-NC-ND 4.0) and BONES-SEED
([BONES-SEED license](https://bones.studio/info/seed-license)). These licenses
restrict sharing the data and clips retargeted from it; read them before redistributing either.

BONES-SEED: Motion Data by [Bones Studio](https://bones.studio/).
