"""Algorithm config for t2-tracking-supermimic."""

from colosseum.config.types.algorithm import SuperMimicConfig


def booster_t2_supermimic_cfg() -> SuperMimicConfig:
  """Deployable actor input: t2-tracking's proprioception (IMU, joints, last action), 10 steps.
  The world model sees the previous action too, for the measured command lag.
  InstantTrack's policy EMA, lr 4e-4 and 5 world-model batches (replay_ratio 8
  keeps our update rate) and Muon without weight decay, 20.48M steps: past it only
  anchor drift still improves. Holosoma-SM's collection noise, std 0.1 on 75% of the envs.
  Holosoma-Local's networks: 64-D scaled-tanh latent, kinematic decoder, wider
  encoder/decoder/critic, history frames t, t-1, t-2, t-4, t-8."""
  return SuperMimicConfig(
    actor_obs="proprio",
    history_length=10,
    dynamics_prev_action=True,
    policy_ema=0.995,
    wm_lr=4e-4,
    policy_lr=4e-4,
    wm_num_batches=5,
    replay_ratio=8,
    learning_steps=20_480_000,
    muon_weight_decay=0.0,
    action_noise_std=0.1,
    noise_free_share=0.25,
    actor_hidden_dims=(2048, 2048, 1024, 1024, 512, 512),
    encoder_hidden_dims=(2048, 1024, 512, 512),
    critic_hidden_dims=(2048, 2048, 1024, 1024, 512, 512),
    latent_dim=64,
    latent_bound="scaled_tanh",
    recon_weight=0.01,
    history_frames=(0, 1, 2, 4, 8),
    mirror_joints_fn="colosseum.robots.t2.mdp.symmetry:mirror_joints",
    mirror_actions_fn="colosseum.robots.t2.mdp.symmetry:mirror_actions_no_wrists",
  )
