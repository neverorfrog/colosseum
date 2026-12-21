#!/usr/bin/env python3
"""Custom PPO training script for Colosseum.

Uses the PPO implementation from colosseum.algorithm.ppo (iros26-derived).
This is independent of mjlab's RSL-RL runner.

Usage:
    pixi run -e train train
    pixi run -e train train task:t1-velocity logger:wandb
    pixi run -e train train task:t1-velocity --task.env.scene.num-envs 2048
    pixi run -e train train task:t1-velocity --task.algo-cfg.learning-steps 10000000
    pixi run -e train train --seed 0 --checkpoint ./logs/run/checkpoints/latest.pt
"""

# Import progress must be emitted between imports to locate startup stalls.
# ruff: noqa: E402

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import tempfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path

# Start before dependency imports, which can block before logging is configured.
if __name__ == "__main__":
  import faulthandler

  faulthandler.dump_traceback_later(60, repeat=True)


def _startup_stage(message: str) -> None:
  if __name__ == "__main__":
    print(f"[train] {message}", file=sys.stderr, flush=True)


def _finish_startup() -> None:
  if __name__ == "__main__":
    faulthandler.cancel_dump_traceback_later()


_startup_stage("Importing W&B...")
import trackio
import wandb
_startup_stage("Importing PyTorch...")
import torch
import torch.distributed as dist
from loguru import logger
_startup_stage("Importing simulation libraries...")
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.torch import configure_torch_backends

# Import tasks to populate registry
_startup_stage("Discovering task configurations...")
import colosseum.tasks  # noqa: F401
_startup_stage("Importing training utilities...")
from colosseum.config.types.experiment import TrainConfig
from colosseum.utils.logger import (
  generate_run_name,
  save_experiment_config,
  setup_loguru,
  setup_trackio,
  setup_wandb,
  start_live_display,
  stop_live_display,
  teardown_wandb,
)
from colosseum.utils.manifest import write_manifest
from colosseum.utils.model_registry import ModelRegistry
from colosseum.utils.policy import build_export
from colosseum.tasks.tracking.export import embedded_export
from colosseum.utils.runs import train_and_finalize
from colosseum.utils.torch import get_device, set_seed


def _make_env(env_cfg: ManagerBasedRlEnvCfg, device: str) -> ManagerBasedRlEnv:
  return env_cfg.class_type(cfg=env_cfg, device=device)


def _init_distributed(use_cuda: bool) -> tuple[bool, int, int, int]:
    """Initialize torch.distributed from torchrun environment variables.

    Returns:
        (is_distributed, world_size, rank, local_rank)
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1

    if not is_distributed:
        return False, 1, 0, 0

    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("Distributed training requested but CUDA is not available.")

    if use_cuda:
        torch.cuda.set_device(local_rank)
        # Keep MuJoCo EGL device aligned with CUDA rank.
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)

    if not dist.is_initialized():
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    return True, world_size, rank, local_rank


def _teardown_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _parse_cuda_devices(cuda_arg: str) -> list[int]:
    """Parse --cuda argument as one or more comma-separated GPU ids."""
    parts = [p.strip() for p in str(cuda_arg).split(",") if p.strip()]
    if not parts:
        raise ValueError("--cuda must contain at least one GPU id, e.g. --cuda 0")

    devices: list[int] = []
    for part in parts:
        try:
            dev = int(part)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --cuda value '{cuda_arg}'. Use integers like 0 or 0,1"
            ) from exc
        if dev < 0:
            raise ValueError(f"--cuda ids must be >= 0, got {dev}")
        devices.append(dev)

    if len(set(devices)) != len(devices):
        raise ValueError(f"Duplicate GPU ids in --cuda: {cuda_arg}")

    return devices


def _save_and_register(algo, task: str, algo_name: str, run_dir: Path, ckpt_name: str, model_name: str | None) -> None:
    """Every run ends up in models/: its last policy, under model_name or the next date id."""
    path = run_dir / "checkpoints" / f"{ckpt_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        algo.save(path, global_step=algo.global_step)
        logger.success(f"Saved {path}")
        if algo.global_step == 0 or not getattr(algo, "supports_onnx_export", True):
            return
        name = model_name or ModelRegistry.next_name(task)
        ModelRegistry.add_checkpoint(task, name, algo_name, path, run_dir, algo.global_step)
        logger.success(f"Registered {task}/{name} (step {algo.global_step:,})")
        logger.info(f"To remove this model: pixi run remove-model {shlex.quote(f'{task}/{name}')}")
    except Exception as e:
        logger.error(f"Failed to save or register {path}: {e}")


def main() -> None:
    """Main training entry point."""
    from colosseum.config.cli import experiment_cli

    _startup_stage("Parsing training configuration...")
    config = experiment_cli(TrainConfig)
    cuda_devices = _parse_cuda_devices(config.cuda)

    # For non-distributed launches, support both:
    # --cuda 1   -> single-GPU run pinned to GPU 1
    # --cuda 0,1 -> auto-relaunch distributed run over GPUs 0 and 1
    pre_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    relaunched = os.environ.get("COLOSSEUM_TRAIN_RELAUNCHED") == "1"
    if config.use_cuda and pre_world_size <= 1:
        if len(cuda_devices) == 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_devices[0])
        elif not relaunched:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, cuda_devices))
            env["COLOSSEUM_TRAIN_RELAUNCHED"] = "1"
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={len(cuda_devices)}",
                "-m",
                "colosseum.scripts.train",
                *sys.argv[1:],
            ]
            print(
                f"[INFO] Relaunching with torchrun on GPUs {env['CUDA_VISIBLE_DEVICES']}",
                flush=True,
            )
            proc = subprocess.Popen(cmd, env=env, start_new_session=True)
            # Each worker has its own startup watchdog. This parent waits for
            # the entire training run, rather than performing more startup.
            _finish_startup()
            try:
                raise SystemExit(proc.wait())
            except KeyboardInterrupt:
                print("\n[INFO] Ctrl+C received, stopping torchrun workers...", flush=True)
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    # torchrun forwards SIGTERM to the workers. Give rank zero
                    # time to save and export instead of killing it after 10s.
                    proc.wait()
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
                raise SystemExit(130)

    is_distributed = False
    world_size = 1
    rank = 0
    local_rank = 0

    try:
        _startup_stage("Initializing distributed training...")
        is_distributed, world_size, rank, local_rank = _init_distributed(config.use_cuda)
        is_main_process = rank == 0

        _startup_stage(f"Building configuration for {config.task.name}...")
        algo_cfg = config.task.algo_cfg
        assert algo_cfg is not None, (
            f"Task '{config.task.name}' has no algo_cfg. "
            "Implement the algo_cfg property in the task's __init__.py."
        )

        if config.learning_steps is not None:
            from dataclasses import replace as dc_replace
            algo_cfg = dc_replace(algo_cfg, learning_steps=config.learning_steps)

        env_cfg = config.task.train_env_cfg

        run_name = config.logger.name or generate_run_name(
            task_name=config.task.name,
            algo_name=algo_cfg.name,
            seed=config.seed,
        )

        config = replace(
            config,
            logger=replace(
                config.logger,
                project=f"colosseum-{config.task.name}",
                group=algo_cfg.name,
                job_type=f"{algo_cfg.name}_{config.task.name}",
            ),
        )

        try:
            run_dir = Path(config.logger.log_dir) / config.task.name / run_name
            _startup_stage("Setting up W&B and run logging...")
            wandb_run, use_trackio = None, False
            if config.logger.backend == "trackio":
                use_trackio = setup_trackio(config.logger, run_dir, is_main_process)
            else:
                wandb_run, _ = setup_wandb(
                    config.logger,
                    config.logger.log_dir,
                    run_dir,
                    is_main_process=is_main_process,
                )

            if is_main_process:
                run_dir.mkdir(parents=True, exist_ok=True)
            else:
                # Use rank-local directory to avoid multi-process file collisions.
                run_dir = run_dir / f"rank_{rank}"
                run_dir.mkdir(parents=True, exist_ok=True)

            setup_loguru(
                run_dir,
                is_main_process=is_main_process,
                console_level=config.logger.console_level,
            )

            logger.info("=" * 80)
            logger.info(f"Task: {config.task.name}")
            logger.info(f"Algorithm: {algo_cfg.name}")
            logger.info(f"Seed: {config.seed}")
            logger.info(f"Num envs: {env_cfg.scene.num_envs}")
            logger.info(f"Distributed: {is_distributed} (world_size={world_size}, rank={rank}, local_rank={local_rank})")
            logger.info(f"Run directory: {run_dir}")
            logger.info("=" * 80)

            if is_main_process:
                save_experiment_config(config, run_dir, wandb_run)

            showcase_recorder = None

            def log_fn(metrics: dict[str, float], step: int) -> None:
                if is_main_process and use_trackio:
                    trackio.log(metrics, step=step)
                elif is_main_process and wandb_run is not None:
                    if showcase_recorder is not None:
                        showcase_recorder.poll_and_upload(wandb_run)
                    wandb.log(metrics, step=step)

        except Exception as e:
            print(f"Failed to set up logging: {e}")
            sys.exit(1)

        # Per-rank seed provides diverse rollout data across GPUs.
        rank_seed = config.seed + rank
        _startup_stage("Configuring PyTorch and selecting device...")
        set_seed(rank_seed)
        configure_torch_backends()

        if is_distributed and is_main_process:
            logger.warning(
                "Using distributed device assignment via LOCAL_RANK."
            )

        # Non-distributed mode has a single visible GPU after pinning above,
        # so always use logical cuda:0.
        device_id = local_rank if is_distributed else 0
        if config.use_cuda and not is_distributed:
            # Keep MuJoCo EGL device aligned with selected CUDA device.
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(device_id)

        device = get_device(cuda=config.use_cuda, device_id=device_id)
        logger.info(f"Using device: {device}")

        assert env_cfg is not None, "Training env config must be provided in the task config."
        _startup_stage("Creating simulation environment...")
        env = _make_env(env_cfg=env_cfg, device=str(device))

        _startup_stage("Creating training algorithm...")
        import importlib
        module_path, class_name = algo_cfg.target.rsplit(":", 1)
        module = importlib.import_module(module_path)
        algo_class = getattr(module, class_name)

        algo = algo_class(
            config=algo_cfg,
            env=env,
            device=device,
            log_fn=log_fn,
            log_interval=config.logger.log_interval,
        )

        algo.attach_metadata(
            experiment_config=config.to_serializable_dict(),
            wandb_run_id=wandb_run.id if wandb_run is not None else None,
            timestamp=datetime.now().isoformat(),
            seed=rank_seed,
            base_seed=config.seed,
            device=str(device),
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
        )

        if is_main_process and run_dir is not None and config.logger.save_interval > 0:
            if (
                wandb_run is not None
                and config.logger.record_video
                and config.task.showcase is not None
            ):
                from colosseum.utils.showcase_video import AsyncShowcaseRecorder

                showcase_recorder = AsyncShowcaseRecorder(config.task.name, run_dir, device="cpu")
            ckpt_dir = run_dir / "checkpoints"
            algo.configure_checkpointing(
              ckpt_dir,
              config.logger.save_interval,
              keep_last_n=config.logger.keep_last_n,
              milestone_interval=config.logger.milestone_interval,
              on_checkpoint_saved=showcase_recorder.maybe_launch if showcase_recorder is not None else None,
            )

        if is_main_process and run_dir is not None and getattr(algo, "supports_onnx_export", True):
            # No deployable ONNX, no training: export the initial weights once.
            _startup_stage("Exporting initial policy and manifest...")
            with tempfile.TemporaryDirectory() as tmp:
                algo._export_onnx(Path(tmp) / "initial.onnx")
            provenance = dict(
                task_name=config.task.name,
                wandb_run_id=wandb_run.id if wandb_run is not None else None,
                wandb_run_path=wandb_run.path if wandb_run is not None else None,
            )
            policy = embedded_export(build_export(algo), env)
            write_manifest(env, policy, run_dir / "manifest.yaml", **provenance)
            algo.export_onnx_on_save = True

        if config.warm_start is not None:
            ws_path = Path(config.warm_start)
            if not ws_path.exists():
                logger.error(f"Warm-start checkpoint does not exist: {ws_path}")
                sys.exit(1)
            logger.info(f"Warm-starting from: {ws_path}")
            import inspect
            if "warm_start" in inspect.signature(algo.load).parameters:
                algo.load(ws_path, warm_start=True)
            else:
                algo.load(ws_path)
            algo.global_step = 0
            algo._restore_env_step_counter()
            logger.info("Weights loaded; global_step reset to 0")
        elif config.checkpoint is not None:
            checkpoint_path = Path(config.checkpoint)
            if not checkpoint_path.exists():
                logger.error(f"Checkpoint file does not exist: {checkpoint_path}")
                sys.exit(1)
            logger.info(f"Resuming from checkpoint: {checkpoint_path}")
            state = algo.load(checkpoint_path)
            logger.info(f"Resumed from step {state.get('global_step', 0)}")

        if is_distributed and dist.is_initialized():
            _startup_stage("Waiting for training workers...")
            dist.barrier()

        _finish_startup()
        logger.info("Starting training...")

        if is_main_process:
            start_live_display()

        def finalize(ckpt_name: str) -> None:
            if ckpt_name == "interrupted":
                logger.warning("Training interrupted; saving and exporting the current policy...")
            if is_main_process:
                stop_live_display()
                _save_and_register(algo, config.task.name, algo_cfg.name, run_dir, ckpt_name, config.model_name)
                if showcase_recorder is not None and wandb_run is not None:
                    showcase_recorder.finish(
                        wandb_run,
                        final_ckpt=run_dir / "checkpoints" / f"{ckpt_name}.pt",
                        step=algo.global_step,
                        interrupted=(ckpt_name == "interrupted"),
                    )
                teardown_wandb()

        train_and_finalize(algo.train, finalize)
        logger.success("Training complete!")
    finally:
        _teardown_distributed()


if __name__ == "__main__":
  try:
    main()
  finally:
    _finish_startup()
