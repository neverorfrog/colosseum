"""AMP (Adversarial Motion Priors) components: discriminator, expert motion dataset,
policy replay buffer, the AmpStyle PPO extension and AmpPPO."""

from colosseum.algorithm.amp.discriminator import AMPDiscriminator
from colosseum.algorithm.amp.motion_dataset import AmpMotionDataset
from colosseum.algorithm.amp.replay_buffer import AMPReplayBuffer
from colosseum.algorithm.amp.style import AmpStyle
from colosseum.algorithm.amp.amp_ppo import AmpPPO

__all__ = ["AMPDiscriminator", "AmpMotionDataset", "AMPReplayBuffer", "AmpPPO", "AmpStyle"]
