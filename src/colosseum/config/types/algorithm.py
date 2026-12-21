from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Type

from dataclasses import field

from pydantic.dataclasses import dataclass

from colosseum.config.types.networks import PpoActorConfig, PpoCriticConfig

if TYPE_CHECKING:
  from colosseum.algorithm.base_algorithm import BaseAlgorithm

# Unified registry: algorithm name (lowercase) → (impl class, config class)
_ALGORITHM_REGISTRY: dict[
  str, tuple[Type["BaseAlgorithm"], Type["AlgorithmConfig"]]
] = {}


def register_algorithm(name: str, config_class: Type["AlgorithmConfig"]):
  """Decorator to register an algorithm implementation alongside its config class.

  Usage:
      @register_algorithm("ppo", config_class=PpoConfig)
      class PPO(BaseAlgorithm):
          ...
  """

  def decorator(cls: Type["BaseAlgorithm"]) -> Type["BaseAlgorithm"]:
    _ALGORITHM_REGISTRY[name] = (cls, config_class)
    cls._algo_name = name
    return cls

  return decorator


@dataclass(frozen=True)
class AlgorithmConfig:
  """Configuration for the reinforcement learning algorithm."""

  name: str = "PPO"
  """Name of the RL algorithm (e.g., 'PPO')."""

  version: str = "v1"
  """Version of the algorithm."""

  target: str = "colosseum.algorithm.ppo:PPO"
  """Import path to the algorithm class."""

  learning_steps: int = 1_000_000
  """Total environment steps to run during training."""

  obs_normalization: bool = True
  """Whether to apply empirical normalization to observations."""

  seed: int | None = None
  """Optional global seed for reproducibility."""

  use_rich_logging: bool = True
  """Whether to use rich logging output in the console."""

  @classmethod
  def reconstruct_from_dict(cls, data: dict) -> "AlgorithmConfig":
    """Reconstruct config from dict, handling nested configs."""
    return cls(**data)


@dataclass(frozen=True)
class PpoConfig(AlgorithmConfig):
  """Configuration for PPO (Proximal Policy Optimization).

  Combines patterns from RSL-RL, holosoma, and CleanRL:
  - Separate actor/critic optimizers (holosoma) or one joint optimizer (RSL-RL)
  - Adaptive KL learning rate scheduling (RSL-RL/holosoma)
  - GAE with timeout bootstrapping
  - Clipped surrogate and value losses
  """

  name: str = "PPO"
  target: str = "colosseum.algorithm.ppo:PPO"

  # On-policy rollout settings
  num_steps_per_env: int = 24
  """Steps collected per environment per rollout before an update."""

  # GAE
  gamma: float = 0.99
  """Discount factor for future rewards."""

  lam: float = 0.95
  """GAE lambda for advantage estimation."""

  # PPO clip
  clip_param: float = 0.2
  """PPO surrogate clipping parameter."""

  use_clipped_value_loss: bool = True
  """Whether to clip the value function loss (RSL-RL/holosoma style)."""

  # Loss coefficients
  value_loss_coef: float = 1.0
  """Coefficient for value function loss."""

  entropy_coef: float = 0.01
  """Coefficient for entropy bonus (encourages exploration)."""

  # Update epochs and mini-batches
  num_learning_epochs: int = 8
  """Number of PPO update epochs per rollout."""

  num_mini_batches: int = 4
  """Number of mini-batches per epoch."""

  # Gradient clipping
  max_grad_norm: float = 1.0
  """Maximum gradient norm for clipping."""

  # Learning rates (separate actor/critic, holosoma style)
  actor_learning_rate: float = 1e-5
  """Learning rate for the actor optimizer."""

  critic_learning_rate: float = 1e-5
  """Learning rate for the critic optimizer."""

  weight_decay: float = 0.001
  """Weight decay for AdamW optimizer (holosoma default)."""

  optimizer: Literal["separate", "single"] = "separate"
  """``separate``: actor and critic AdamW optimizers with their own adaptive learning
  rates (holosoma); AMP needs it. ``single``: one AdamW over actor and critic, at the
  actor learning rate (rsl_rl)."""

  # Adaptive KL learning rate scheduling (RSL-RL/holosoma style)
  desired_kl: float | None = 0.01
  """Target KL divergence for adaptive LR. None disables adaptive scheduling."""

  schedule: str = "adaptive"
  """LR schedule: 'adaptive' (KL-based) or 'fixed'."""

  # Symmetry loss (holosoma-style left-right mirror equivariance)
  symmetry_loss_coef: float = 0.0
  """Coefficient for the actor symmetry loss. 0.0 disables it entirely.
    Requires actor obs terms to use MirrorableObservationTermCfg with mirror_fn set."""

  symmetry_critic_coef: float = 0.0
  """Coefficient for the critic symmetry loss (MSE between V(obs) and V(mirror(obs))).
    Requires critic obs terms with mirror_fn set."""

  symmetry_data_augmentation: bool = False
  """If True, double the minibatch via observation/action mirroring during PPO update.
    The policy sees both original and mirrored transitions during training."""

  # Multi-critic reward groups (MCAL, Mysore et al. 2022)
  reward_groups: dict[str, tuple[str, ...]] | None = None
  """Optional reward-term grouping for multi-critic training.

  Maps group name -> reward term name patterns (regex, fullmatch). Each group
  gets its own value head; GAE advantages are normalized per group and summed,
  so sparse task rewards are not drowned by dense style/regularization terms.
  Each active term joins the first group matching it, and every term must match
  one. AmpPPO adds a "style" group last. None (default) keeps the single-critic
  behavior."""

  reward_group_coefs: dict[str, float] | None = None
  """Optional per-group coefficients applied when summing the normalized
  per-group advantages (default 1.0, "style" included); unknown names raise."""

  critic_warmup_steps: int = 0
  """Transitions (global_step) at the start of training in which only the critic learns
    and the learning rates hold: a warm-started actor is not steered by a fresh critic."""

  # Network configs
  actor: PpoActorConfig = PpoActorConfig()
  """Configuration for the PPO actor network."""

  critic: PpoCriticConfig = PpoCriticConfig()
  """Configuration for the PPO critic network."""

  @classmethod
  def reconstruct_from_dict(cls, data: dict) -> "PpoConfig":
    """Reconstruct PpoConfig from dict, handling nested network configs."""
    if "actor" in data and isinstance(data["actor"], dict):
      data["actor"] = PpoActorConfig(**data["actor"])
    if "critic" in data and isinstance(data["critic"], dict):
      data["critic"] = PpoCriticConfig(**data["critic"])
    return cls(**data)


@dataclass(frozen=True)
class AmpPpoConfig(PpoConfig):
  """Plain PPO + an AMP discriminator (Peng et al. 2021), trained from scratch.

  Adds an adversarial style prior on top of vanilla PPO: an extra ``amp``
  observation group feeds a discriminator trained against a reference motion
  clip; its score is blended into the per-step reward. No frozen base skill /
  residual — the policy learns the full task (e.g. velocity-tracked walking)
  from scratch, with the discriminator supplying the gait style.
  """

  name: str = "AmpPPO"
  target: str = "colosseum.algorithm.amp:AmpPPO"

  amp_motions: str = ""
  """The ``motions.yaml`` selecting the discriminator's expert clips, resolved when the
  algorithm is built."""

  amp_obs_group: str = "amp"
  """Observation group holding the AMP state."""

  amp_joint_names: list[str] | None = None
  """Joint name patterns the AMP state covers (default = all joints). Mirror of the
    amp obs group's ``joint_names`` so the expert dataset slices the same columns
    (e.g. exclude the head). ``None`` keeps all joints."""

  amp_anchor_body: str = "Trunk"
  """Name of the base/root body in the npz, used for yaw-frame base velocities."""

  amp_state_terms: list[str] | None = None
  """Ordered AMP state term names, the keys of the env's amp obs group. Known to
    ``AmpMotionDataset``: joint_pos, joint_vel, projected_gravity, base_ang_vel,
    base_lin_vel, body_pos, foot_contact."""

  amp_key_bodies: list[str] = field(default_factory=list)
  """Body names for the ``body_pos`` state term (root frame): the feet, feet and hands,
  or the whole body."""

  amp_velocity_ranges: list[tuple[float, float]] | None = None
  """``[(vx), (vy), (wz)]`` min/max. Expert transitions outside these velocity labels
    are not sampled. ``None`` keeps every frame."""

  amp_min_motion: tuple[float, float] | None = None
  """``(planar speed m/s, |yaw rate| rad/s)``: expert frames below both are not sampled,
    so standing is not style-rewarded. ``None`` keeps every frame."""

  amp_mirror: bool = False
  """Add the left-right mirrored copy of every expert clip, and mirror a random half
    of every policy minibatch the discriminator trains on. Turn on with symmetry."""

  amp_mirror_indices: list[int] = field(default_factory=list)
  amp_mirror_signs: list[float] = field(default_factory=list)
  """The robot's joint mirror map (JOINT_MIRROR_INDICES / JOINT_MIRROR_SIGNS of its
    ``mdp/symmetry.py``), needed with ``amp_mirror``."""

  amp_loss: Literal["wgan", "wgan_raw"] = "wgan"
  """Discriminator objective and matching style reward.

    ``wgan`` (arXiv:2511.03996): critic bounded by tanh(0.4 D), gradient penalty on
    expert/policy interpolates, reward 1 + tanh(0.4 D). ``wgan_raw``: the same
    critic without tanh, plus ``amp_drift_coef`` times the squared midpoint of the
    expert/policy means; reward softplus((D - mu) / sigma), with mu, sigma the mean
    and std of D over the latest rollout's windows."""

  amp_drift_coef: float = 0.01
  """``wgan_raw`` only: weight of the drift term that pins the critic's offset."""

  amp_reward_coef: float = 0.5
  """Scale of the style reward before mixing."""

  amp_style_weight: float = 0.5
  """Convex mix ``(1 - w) * task + w * step_dt * amp_reward_coef * style``."""

  amp_discr_hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
  """Discriminator trunk widths."""

  amp_replay_buffer_size: int = 100_000
  """Capacity of the policy AMP-transition replay buffer."""

  amp_num_learning_epochs: int | None = None
  """Passes over the replay data per iteration for the discriminator, in
    ``num_mini_batches`` minibatches each. ``None`` uses ``num_learning_epochs``."""

  amp_learning_rate: float = 1e-3
  """Learning rate for the discriminator optimizer."""

  amp_weight_decay: float = 1e-3
  """Weight decay for the discriminator optimizer."""

  amp_grad_pen_lambda: float = 10.0
  """Gradient penalty weight: ``lambda (||grad|| - 1)^2`` on expert/policy interpolates."""

  amp_history_steps: int = 2
  """Consecutive AMP frames the discriminator scores as one sample. 2 is the
    classic (s, s') transition. After a reset, steps whose window would reach
    into the previous episode get task reward only and stay out of the replay."""

  amp_history_stride: int = 1
  """Control steps between the frames of a window: K frames spanning
    ``(K - 1) * stride + 1`` steps."""


@dataclass(frozen=True)
class SuperMimicConfig(AlgorithmConfig):
  """Configuration for SuperMimic (world-model + BPTT motion tracking)."""

  name: str = "SuperMimic"
  target: str = "colosseum.algorithm.supermimic.algorithm:SuperMimic"
  learning_steps: int = 40_960_000
  """Total env steps (e.g. 10,000 iters x 4,096 envs )."""
  obs_normalization: bool = False
  """SuperMimic normalizes state/goal internally via EmpiricalNormalization."""

  buffer_size: int = 500
  actor_obs: Literal["rep_state", "proprio"] = "rep_state"
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  dynamics_prev_action: bool = False
  """Also feed the world model the previous action, which a command lag under one
  policy step still applies for part of the step."""
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  """Action decoder widths (and the encoder's, unless ``encoder_hidden_dims`` is set)."""
  encoder_hidden_dims: tuple[int, ...] | None = None
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_dim: int = 32
  latent_bound: Literal["tanh", "scaled_tanh"] = "tanh"
  """scaled_tanh: Holosoma's (tanh(h + s) l - o) / w, range (-1.00, 0.94)."""
  recon_weight: float = 0.0
  """Weight of a kinematic decoder rebuilding the normalized goal from the latent."""
  history_frames: tuple[int, ...] | None = None
  """History frames the decoder sees, as steps back from t (Holosoma: 0, 1, 2, 4, 8); None: all."""
  latent_bc_weight: float = 1e-1
  slot_mix: dict[str, float] = field(
    default_factory=lambda: {"motion": 1.0, "velocity": 0.0}
  )
  replay_ratio: int = 16
  action_noise_std: float = 0.0
  noise_free_share: float = 0.0
  """Share of envs (the last ones) collecting without action noise; Holosoma-SM: 0.25 at std 0.1."""

  # World model learner
  wm_lr: float = 2e-4
  wm_num_batches: int = 10
  wm_batch_size: int = 1024
  wm_horizon: int = 8

  # BPTT / Actor-Critic learner
  policy_lr: float = 2e-4
  policy_num_batches: int = 1
  policy_batch_size: int = 2048
  policy_horizon: int = 16
  policy_ema: float = 0.0
  """Decay of a Polyak average of the actor (InstantTrack's ``--pi_ema 0.995``), updated
  after every policy update; 0: off. Checkpoints, evaluation and export use the average,
  collection the live actor."""
  policy_ref_action: bool = False
  """Build the action on the next reference joint pose (InstantTrack's ``--pi_ref_skip``):
  a = (q_ref - default) / scale + network output, with a near-zero last layer at
  init, so an untrained policy commands the reference."""
  muon_weight_decay: float = 0.1
  """Weight decay of Muon on the hidden weight matrices (world model, policy, critic);
  torch's default. InstantTrack uses 0."""
  wm_mirror: float = 0.0
  """Share of each world-model batch replaced by its left-right mirror image
  (InstantTrack's ``--wm_mirror 0.5``); needs ``mirror_joints_fn``/``mirror_actions_fn``."""
  mirror_joints_fn: str | None = None
  """``module:function`` mirroring a tensor over all robot joints (positions, velocities)."""
  mirror_actions_fn: str | None = None
  """``module:function`` mirroring an action tensor."""
  contact_reward: float = 0.0
  """Weight of InstantTrack's contact reward (``--contact_reward 0.25``), imagination
  only: a smooth foot-contact indicator matched to the reference's contact, plus low
  horizontal foot speed while the reference foot is down. 0: off."""
  fail_reset: float = 0.0
  """Share of resets starting 1 s before where episodes recently failed (InstantTrack's
  ``--fail_reset 0.3``); 0: off."""
  gamma: float = 0.99
  lam: float = 0.95
  use_critic: bool = True

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  use_cuda_graphs: bool = True
