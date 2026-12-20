"""
Reinforcement Learning Algorithms and Policy Architectures.

Exposes:
- ActorCritic: Multi-layer perceptron with Gaussian policy & state-value heads
- RolloutBuffer: On-policy buffer with GAE advantage computation
- PPO: Proximal Policy Optimization algorithm with clipped objective
- PPOConfig: Configuration dataclass for PPO hyperparameters
- compute_vector_gae, truncation_bootstrap_values, vector_autoreset_mode:
  Vectorized GAE with distinct time-limit bootstrap and episode-boundary masks

Author: Youseef Abdel Tawwab
"""

from .network import ActorCritic, NumpyMLP
from .buffer import RolloutBuffer
from .ppo import PPO, PPOConfig
from .vector_gae import (
    compute_vector_gae,
    truncation_bootstrap_values,
    vector_autoreset_mode,
)

__all__ = [
    "ActorCritic",
    "NumpyMLP",
    "RolloutBuffer",
    "PPO",
    "PPOConfig",
    "compute_vector_gae",
    "truncation_bootstrap_values",
    "vector_autoreset_mode",
]
