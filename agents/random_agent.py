"""
Random policy baseline for EmbodiedVision AI.

Provides a non-learning reference agent for evaluating
reinforcement learning and agentic reasoning models.
"""

import numpy as np


class RandomAgent:
    """Agent that selects actions uniformly at random."""

    def __init__(self, action_space, seed=42):
        self.action_space = action_space
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        """Reset the agent's random number generator."""

        if seed is not None:
            self.seed = seed

        self.rng = np.random.default_rng(self.seed)

    def select_action(self, observation):
        """Select an action without using observations."""

        return int(
            self.rng.integers(
                0, self.action_space.n
            )
        ) + int(self.action_space.start)

    def predict(self, observation, deterministic=False):
        """Return action and optional recurrent state."""

        return self.select_action(observation), None

    def get_info(self):
        """Return agent metadata for experiment tracking."""

        return {
            "agent_name": "RandomAgent",
            "policy_type": "random",
            "learning_enabled": False,
            "seed": self.seed,
        }
