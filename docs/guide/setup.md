# Setup

## Requirements

- Linux x86-64 and an NVIDIA GPU whose driver supports **CUDA 13** (the lockfile pins PyTorch
  2.14.1 + CUDA 13.0; check with `nvidia-smi`)
- Git, and curl if [Pixi](https://pixi.sh) is not installed

Pixi provides Python and every dependency; no system Python is needed.

## Install

```bash
git clone https://github.com/neverorfrog/colosseum.git && cd colosseum
./setup.sh
```

`setup.sh` installs Pixi if missing, initializes the submodules, installs the locked `default`
environment and checks the imports. Re-run the same command after a failure: finished steps
are reused. If it installed Pixi, open a new shell before running `pixi` yourself.

| Option | Effect |
|---|---|
| `--retarget` | Also install the `retarget` environment (needed to build motions) |
| `--docs` | Also install the docs environment |

## Check the installation

```bash
pixi run python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
git submodule status --recursive               # no leading -, + or U
```

## Datasets

Locomotion needs no data. [Tracking](tracking.md) and AMP need motion clips, which you build
from raw mocap: no motion data is distributed with this repository, because the datasets'
licenses restrict it. Download a raw dataset into `data/` from its owner:

```bash
pixi run -e datasets download --dataset <name>
```

| Name | Size | Access | Contents |
|---|---|---|---|
| `lafan` | ~333 MB | Public, CC BY-NC-ND 4.0 | Ubisoft LAFAN1 BVHs |
| `bones-seed` | ~43 GB | Accept the [license](https://bones.studio/info/seed-license) at [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed), then log in to Hugging Face or set `HF_TOKEN` | BONES-SEED Uniform archive, metadata and rig files |

`lafan` and `bones-seed` are pinned to one revision and checked against its hashes. Each
dataset's license applies to the clips you retarget from it: check it before sharing them.

## Environments

| Environment | Used for |
|---|---|
| `default` | Training, evaluation, export (`pixi run ...`) |
| `retarget` | Retargeting: SOMA (BONES-SEED), OmniRetarget (LAFAN, MVNX); `pixi run retarget` |
| `datasets` | Dataset downloads |
| `docs` | This site: `pixi run -e docs docs` |

Install one later with `pixi install --locked -e <name>`.

Initialize submodules before running Pixi, including after pulling updates:

```bash
git submodule update --init --recursive
```

Pixi checks local dependencies across environments when updating the lockfile, so a
missing `external/soma-retargeter` can also block training.
