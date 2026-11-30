"""
Rule-based heuristic agent for EmbodiedVision AI.

Provides a non-learning exploration baseline for
comparison with random and trained policies.
"""

import numpy as np


class HeuristicAgent:
    """Rule-based exploration agent for MiniGrid."""

    LEFT = 0
    RIGHT = 1
    FORWARD = 2
    PICKUP = 3
    DROP = 4
    TOGGLE = 5
    DONE = 6

    def __init__(self, action_space, seed=42):

        self.action_space = action_space
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.step_count = 0

        self.action_history = []

    def reset(self, seed=None):
        """Reset agent state before a new episode."""

        if seed is not None:
            self.seed = seed

        self.rng = np.random.default_rng(self.seed)
        self.step_count = 0
        self.action_history = []

    def select_action(self, observation):
        """Select an action using exploration rules."""

        self.step_count += 1

        if self.step_count % 11 == 0:
            action = self.TOGGLE

        elif self.step_count % 7 == 0:
            action = self.PICKUP

        elif self.step_count % 5 == 0:
            action = int(
                self.rng.choice(
                    [self.LEFT, self.RIGHT]
                )
            )

        else:
            action = int(
                self.rng.choice(
                    [
                        self.FORWARD,
                        self.LEFT,
                        self.RIGHT,
                    ],
                    p=[0.70, 0.15, 0.15],
                )
            )

        if not self.action_space.contains(action):
            action = int(self.action_space.sample())

        self.action_history.append(action)

        return action

    def predict(self, observation, deterministic=False):
        """Return action and optional recurrent state."""

        return self.select_action(observation), None

    def get_info(self):
        """Return agent metadata for research evaluation."""

        return {
            "agent_name": "HeuristicAgent",
            "policy_type": "rule_based_exploration",
            "learning_enabled": False,
            "seed": self.seed,
            "steps": self.step_count,
        }
