"""Logging utilities for training experiments.

This module provides functions to configure loguru and W&B logging,
following the patterns from holosoma and mjlab.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from loguru import logger
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import wandb
from colosseum.config.types.logger import LoggerConfig

if TYPE_CHECKING:
  from colosseum.config.types.experiment import BaseExperimentConfig

console = Console()
_live: Live | None = None


def start_live_display() -> None:
  global _live
  if _live is None:
    _live = Live(console=console, auto_refresh=False)
    _live.start()


def stop_live_display() -> None:
  global _live
  if _live is not None:
    _live.stop()
    _live = None


def generate_run_name(
    task_name: str,
    algo_name: str,
    scenario: str | None = None,
    seed: int | None = None,
) -> str:
    """Generate a timestamped run name for W&B.

    Args:
        task_name: Name of the task (e.g., "t1-velocity-rough")
        algo_name: Name of the algorithm (e.g., "ppo")
        scenario: Optional scenario name
        seed: Optional seed for reproducibility

    Returns:
        Run name in format: <task>-<algo>-<scenario>-<seed>-YYYYMMDD-HHMMSS
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    parts = [task_name, algo_name]
    if scenario:
        parts.append(scenario)
    if seed is not None:
        parts.append(str(seed))
    parts.append(timestamp)

    return "-".join(parts)


def setup_loguru(
    run_dir: str | Path,
    is_main_process: bool = True,
    console_level: str | None = None,
) -> None:
    """Configure loguru for console and file logging.

    Args:
        run_dir: Directory for this specific run (will save train.log here)
        is_main_process: If False, suppresses console output (for distributed training)
        console_level: Console log level. If None, uses LOGURU_LEVEL env var or "INFO"
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Remove default handler
    logger.remove()

    # Add console handler (only for main process in distributed training)
    if is_main_process:
        if console_level is None:
            console_level = os.environ.get("LOGURU_LEVEL", "INFO").upper()

        logger.add(
            sys.stdout,
            level=console_level,
            colorize=True,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<level>{message}</level>",
        )

    # Add file handler with rotation (always, even for non-main processes)
    log_file = run_dir / "train.log"
    logger.add(
        log_file,
        level="DEBUG",
        rotation="100 MB",
        retention="1 week",
        enqueue=True,  # Thread-safe
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
    )

    logger.info(f"Loguru configured. Logs saved to: {log_file}")


def save_experiment_config(
    config: BaseExperimentConfig,
    log_dir: str | Path,
    wandb_run: Any | None = None,
) -> Path:
    """Save experiment configuration to YAML and optionally upload to W&B.

    Args:
        config: Full experiment configuration to save
        log_dir: Directory where config.yaml will be saved
        wandb_run: Optional W&B run object. If provided, uploads config to W&B.

    Returns:
        Path to the saved config file
    """
    from colosseum.config.types.experiment import TrainConfig as ExperimentConfig

    if not isinstance(config, ExperimentConfig):
        logger.warning(
            f"save_experiment_config: config is {type(config)}, not TrainConfig. "
            "Skipping config save."
        )
        return Path(log_dir) / "config.yaml"

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Save to YAML file
    config_path = log_dir / "config.yaml"
    config.save_config(str(config_path))
    logger.info(f"Experiment config saved to: {config_path}")

    # Upload to W&B if enabled
    if wandb_run is not None:
        wandb.save(str(config_path), policy="now")

    return config_path


def _save_git_snapshot(run_dir: Path) -> None:
    """Save the working-tree diff against HEAD and upload it to W&B.

    wandb's built-in code saving (go-git) fails to open this repo and diffs
    against the upstream commit rather than HEAD, so we capture it ourselves:
    reconstruct with `git checkout <commit> && git apply diff.patch`.

    Untracked files are included: a task whose config files are still untracked
    (as t2-kick's were on 2026-10-16) is otherwise unreconstructible from the
    snapshot. They are staged intent-to-add into a THROWAWAY index so the real
    one is untouched; .gitignore still applies, so logs/ and models/ stay out.

    Files are written into run_dir and registered with `wandb.save(policy="now")`
    (the same pattern as config.yaml); simply writing into run.dir does NOT
    upload them in online mode.
    """
    import os
    import subprocess
    import tempfile

    repo = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
            subprocess.check_call(
                ["git", "read-tree", "HEAD"], cwd=repo, env=env, stderr=subprocess.DEVNULL
            )
            subprocess.check_call(
                ["git", "add", "-A", "-N"], cwd=repo, env=env, stderr=subprocess.DEVNULL
            )
            # Against HEAD, not the index: that keeps deletions in the patch while
            # the intent-to-add entries bring the untracked files in as additions.
            diff = subprocess.check_output(
                ["git", "diff", "HEAD", "--binary"],
                cwd=repo,
                text=True,
                env=env,
                stderr=subprocess.DEVNULL,
            )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.warning(f"Could not capture git snapshot: {e}")
        return

    commit_path = run_dir / "git_commit.txt"
    diff_path = run_dir / "diff.patch"
    commit_path.write_text(commit + "\n")
    diff_path.write_text(diff)
    if wandb.run is not None:
        wandb.save(str(commit_path), base_path=str(run_dir), policy="now")
        wandb.save(str(diff_path), base_path=str(run_dir), policy="now")
    logger.info(f"Saved git snapshot: commit {commit[:9]}, diff {len(diff)} bytes")


def setup_wandb(
    config: LoggerConfig,
    base_log_dir: str | Path,
    run_dir: Path,
    is_main_process: bool = True,
) -> tuple[Any | None, Path | None]:
    """Initialize W&B and return the run directory.

    Args:
        config: Logger configuration
        base_log_dir: Base directory for logs (e.g., "./logs")
        run_dir: Run directory (e.g., "./logs/t1-kick/t1-kick-ResidualPPO-0-20251230_143055")
        is_main_process: If False, skips W&B initialization (for distributed training)

    Returns:
        Tuple of (wandb.Run, run_directory_path). Both None if W&B is disabled.
    """
    if not is_main_process:
        return None, None

    # Skip if disabled
    if not config.enabled or config.mode == "disabled":
        logger.info("W&B logging disabled")
        return None, None

    base_log_dir = Path(base_log_dir)
    base_log_dir.mkdir(parents=True, exist_ok=True)
    run_name = run_dir.name

    # Configure W&B environment
    os.environ["WANDB_DIR"] = str(base_log_dir)
    os.environ["WANDB_DISABLE_CODE"] = "true"  # Don't save code snapshots
    os.environ["WANDB_SILENT"] = "true"  # Reduce console output

    if config.id:
        wandb_id = config.id
    else:
        wandb_id = run_name.replace("_", "-")  # W&B IDs can't contain underscores

    wandb_kwargs: dict[str, Any] = {
        "project": config.project,
        "name": config.name or run_name,  # Display name in W&B UI
        "id": wandb_id,  # Folder name (must be unique)
        "dir": str(base_log_dir),
        "mode": config.mode,
        "resume": "allow",  # Allow resuming if same ID is used again
    }

    # Add optional parameters
    if config.entity:
        wandb_kwargs["entity"] = config.entity
    if config.group:
        wandb_kwargs["group"] = config.group
    if config.tags:
        wandb_kwargs["tags"] = list(config.tags)
    if config.job_type:
        wandb_kwargs["job_type"] = config.job_type
    if config.resume is not None:
        wandb_kwargs["resume"] = config.resume  # Override default "allow"

    # Initialize W&B
    run = wandb.init(**wandb_kwargs)

    if run is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        # Persist wandb run ID so it can be looked up later
        (run_dir / "wandb_id.txt").write_text(run.id)
        _save_git_snapshot(run_dir)
        logger.info(f"W&B initialized: {run.url}")
        logger.info(f"Run directory: {run_dir}")
        return run, run_dir
    else:
        logger.warning("W&B initialization returned None")
        return None, None


_trackio_started = False


def setup_trackio(config: LoggerConfig, run_dir: Path, is_main_process: bool = True) -> bool:
    """Start a trackio run named after run_dir; True if it is logging.

    Local by default (``trackio show`` opens the dashboard). With ``TRACKIO_SERVER_URL``
    (and ``TRACKIO_WRITE_TOKEN``) set, it goes to that server if it answers at launch,
    else locally.
    """
    if not is_main_process or not config.enabled:
        return False
    import urllib.request

    import trackio

    url = os.environ.get("TRACKIO_SERVER_URL")
    if url:
        base = url.split("?")[0]
        try:
            urllib.request.urlopen(base, timeout=3)
            logger.info(f"trackio: sending to {base}")
        except OSError as e:
            del os.environ["TRACKIO_SERVER_URL"]
            logger.warning(f"trackio: {base} unreachable ({e}); logging locally instead")
    trackio.init(project=config.project, name=run_dir.name, group=config.group, resume="allow", embed=False)
    global _trackio_started
    _trackio_started = True
    run_dir.mkdir(parents=True, exist_ok=True)
    _save_git_snapshot(run_dir)
    logger.info(f"trackio initialized: project {config.project}, run {run_dir.name}")
    return True


def extract_episode_metrics(
    log_dict: dict[str, torch.Tensor | float | int]
) -> dict[str, float]:
    """Extract episode metrics from mjlab's info["log"] dict.

    mjlab's RewardManager returns metrics like:
        {"Episode_Reward/reach_goal": tensor(0.856), ...}

    This function converts them to Python scalars for logging.

    Args:
        log_dict: The info["log"] dict from env.step() or env.reset()

    Returns:
        Dictionary with same keys but Python float values
    """
    extracted = {}
    for key, value in log_dict.items():
        if isinstance(value, torch.Tensor):
            extracted[key] = value.item()
        else:
            extracted[key] = float(value)
    return extracted


def teardown_wandb() -> None:
    """Cleanly finish the W&B or trackio run."""
    try:
        if wandb.run is not None:
            logger.info("Finishing W&B run...")
            wandb.finish()
    except ImportError:
        pass
    if _trackio_started:
        sys.modules["trackio"].finish()


def log_training_step(
    step: int,
    total_steps: int,
    loss_dict: dict[str, float],
    episode_metrics: dict[str, float] | None = None,
    curriculum_step: int | None = None,
    collection_time: float = 0.0,
    learning_time: float = 0.0,
    elapsed_time: float = 0.0,
    num_envs: int = 1,
    log_interval: int = 1,
    title: str = "Training Progress",
    use_rich: bool = True,
    steps_per_log_step: int = 1,
) -> None:
    """Log training step to console only (Rich or loguru).

    This function provides CONSOLE OUTPUT ONLY. W&B logging should be handled
    separately via log_fn passed to the algorithm. This avoids double logging
    and prefix confusion.

    Args:
        step: Current training step
        total_steps: Total number of training steps
        loss_dict: Dictionary of training losses (averaged over log_interval)
        episode_metrics: Optional episode metrics from environment (already prefixed)
        curriculum_step: Optional common_step_counter value used by curriculum
        collection_time: Time spent collecting data since last log (seconds)
        learning_time: Time spent learning since last log (seconds)
        elapsed_time: Total time elapsed since training started (seconds)
        num_envs: Number of parallel environments
        log_interval: Number of steps between logs (for FPS calculation)
        title: Title for the output panel
        use_rich: If True, use Rich panels; if False, use loguru (default: True)
    """
    # Calculate FPS (total samples / total time)
    total_time = collection_time + learning_time
    total_samples = num_envs * log_interval * steps_per_log_step
    fps = total_samples / total_time if total_time > 0 else 0

    # Console output - choose between Rich and loguru
    if use_rich:
        # Rich panel output (clean, visual)
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="white")

        # Progress header
        progress_pct = (step / total_steps * 100) if total_steps > 0 else 0
        header = Text()
        header.append(f"Step {step:,}/{total_steps:,}", style="bold white")
        header.append(f" ({progress_pct:.1f}%)", style="dim white")

        # Performance metrics
        table.add_row("", "")  # Spacer
        table.add_row("Performance", "", style="bold yellow")
        table.add_row("  FPS", f"{fps:,.0f} steps/s")
        table.add_row("  Interval Time", f"{total_time:.3f}s")
        table.add_row("    - Collection", f"{collection_time:.3f}s")
        table.add_row("    - Learning", f"{learning_time:.3f}s")

        # Format elapsed time nicely (hours:minutes:seconds)
        hours, remainder = divmod(int(elapsed_time), 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours > 0:
            elapsed_str = f"{hours:02d}h {minutes:02d}m {seconds:02d}s"
        elif minutes > 0:
            elapsed_str = f"{minutes:02d}m {seconds:02d}s"
        else:
            elapsed_str = f"{seconds:.1f}s"
        table.add_row("  Elapsed", elapsed_str, style="bold green")

        # Training info
        if curriculum_step is not None:
            table.add_row("", "")  # Spacer
            table.add_row("Training Info", "", style="bold yellow")
            table.add_row("  Curriculum/step", f"{curriculum_step:,}")

        # Training losses
        if loss_dict:
            table.add_row("", "")  # Spacer
            table.add_row("Training Losses", "", style="bold yellow")
            for k, v in loss_dict.items():
                table.add_row(f"  {k}", f"{v:.6f}")

        # Episode metrics
        if episode_metrics:
            table.add_row("", "")  # Spacer
            table.add_row("Episode Metrics", "", style="bold yellow")
            for k, v in episode_metrics.items():
                # Format based on magnitude
                if abs(v) < 0.01:
                    formatted = f"{v:.6f}"
                elif abs(v) < 10:
                    formatted = f"{v:.4f}"
                else:
                    formatted = f"{v:.2f}"
                table.add_row(f"  {k}", formatted)

        # Create panel
        panel = Panel(
            table,
            title=f"[bold]{title}[/bold]",
            subtitle=header,
            border_style="blue",
            padding=(1, 2),
        )

        # Print to console (or update in-place if live display is active)
        if _live is not None:
          _live.update(panel)
          _live.refresh()
        else:
          console.print(panel)
    else:
        # Loguru text output (traditional)
        progress_pct = (step / total_steps * 100) if total_steps > 0 else 0

        # Build log message
        lines = []
        lines.append("=" * 80)
        lines.append(f"Step {step:,}/{total_steps:,} ({progress_pct:.1f}%)")
        lines.append("-" * 80)
        lines.append(
            f"Performance: {fps:,.0f} steps/s | Collection: {collection_time:.3f}s | Learning: {learning_time:.3f}s"
        )

        if curriculum_step is not None:
            lines.append("-" * 80)
            lines.append("Training Info:")
            lines.append(f"  {'Curriculum/step':.<30} {curriculum_step:,}")

        if loss_dict:
            lines.append("-" * 80)
            lines.append("Training Losses:")
            for k, v in loss_dict.items():
                lines.append(f"  {k:.<30} {v:.6f}")

        if episode_metrics:
            lines.append("-" * 80)
            lines.append("Episode Metrics:")
            for k, v in episode_metrics.items():
                if abs(v) < 0.01:
                    formatted = f"{v:.6f}"
                elif abs(v) < 10:
                    formatted = f"{v:.4f}"
                else:
                    formatted = f"{v:.2f}"
                lines.append(f"  {k:.<30} {formatted}")

        lines.append("=" * 80)

        # Log as single multiline message
        logger.info("\n" + "\n".join(lines))
