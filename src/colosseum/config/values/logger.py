from dataclasses import replace

from colosseum.config.types.logger import LoggerConfig

WANDB = LoggerConfig(
  enabled=True,
  project="colosseum",
  mode="online",
  log_interval=1_000,
  save_interval=50_000_000,
  keep_last_n=2,
  milestone_interval=200_000_000,
  log_dir="./logs",
  console_level="INFO",
)

TRACKIO = replace(WANDB, backend="trackio")

DISABLED = LoggerConfig(
  enabled=False,
  mode="disabled",
)

DEFAULTS = {
  "trackio": TRACKIO,
  "wandb": WANDB,
  "disabled": DISABLED,
}
