"""Algorithm config for t2-velocity (PPO)."""

from colosseum.config.types.algorithm import PpoConfig
from colosseum.config.types.networks import (
  PpoActorConfig,
  PpoCriticConfig,
)


def booster_t2_ppo_cfg() -> PpoConfig:
  return PpoConfig(
    learning_steps=1_000_000_000,
    num_learning_epochs=5,
    symmetry_loss_coef=1.0,
    symmetry_data_augmentation=True,
    actor=PpoActorConfig(
      hidden_layers=[512, 256, 128],
      activation="elu",
    ),
    critic=PpoCriticConfig(hidden_layers=[512, 256, 128], activation="elu"),
  )
