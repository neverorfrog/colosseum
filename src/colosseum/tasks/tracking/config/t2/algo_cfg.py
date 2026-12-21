"""Algorithm config for t2-tracking: mjlab's BeyondMimic tracking PPO."""

from colosseum.config.types.algorithm import PpoConfig
from colosseum.config.types.networks import PpoActorConfig, PpoCriticConfig


def booster_t2_tracking_ppo_cfg() -> PpoConfig:
  """Single Adam over actor and critic at 1e-3, adaptive KL 0.01, 4 minibatches,
  initial noise std 1.0."""
  return PpoConfig(
    name="PPO",
    target="colosseum.algorithm.ppo:PPO",
    learning_steps=1_000_000_000,
    num_steps_per_env=24,
    gamma=0.99,
    lam=0.95,
    clip_param=0.2,
    use_clipped_value_loss=True,
    value_loss_coef=1.0,
    entropy_coef=0.005,
    num_learning_epochs=5,
    num_mini_batches=4,
    max_grad_norm=1.0,
    optimizer="single",
    actor_learning_rate=1e-3,
    critic_learning_rate=1e-3,
    weight_decay=0.0,
    desired_kl=0.01,
    schedule="adaptive",
    obs_normalization=True,
    actor=PpoActorConfig(
      hidden_layers=[512, 256, 128],
      activation="elu",
      init_noise_std=1.0,
      min_noise_std=0.01,
    ),
    critic=PpoCriticConfig(hidden_layers=[512, 256, 128], activation="elu"),
  )
