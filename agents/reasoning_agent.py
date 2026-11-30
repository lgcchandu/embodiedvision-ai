"""
EmbodiedVision AI
Memory-assisted reasoning agent.

Implements observation-aware exploration, episodic
memory, repeated-observation detection, and rule-based
action selection for MiniGrid research.
"""

import numpy as np

from agents.memory import EnvironmentalMemory


class ReasoningAgent:
    """Memory-assisted exploration policy."""

    LEFT = 0
    RIGHT = 1
    FORWARD = 2
    PICKUP = 3
    DROP = 4
    TOGGLE = 5
    DONE = 6

    def __init__(
        self,
        action_space,
        seed=42,
        memory_capacity=1000,
        memory_enabled=True,
    ):

        self.action_space = action_space
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.memory_enabled = memory_enabled

        self.memory = EnvironmentalMemory(
            capacity=memory_capacity
        )

        self.step_count = 0
        self.last_reason = None

    def reset(self, seed=None):

        if seed is not None:
            self.seed = seed

        self.rng = np.random.default_rng(self.seed)

        self.memory.clear()
        self.step_count = 0
        self.last_reason = None

    def select_action(self, observation):

        self.step_count += 1

        visits = (
            self.memory.visit_count(observation)
            if self.memory_enabled
            else 0
        )

        # Detect repeated observations.
        if visits >= 3:

            action = int(
                self.rng.choice(
                    [self.LEFT, self.RIGHT]
                )
            )

            self.last_reason = "Repeated observation"

        # Periodically attempt environment interaction.
        elif self.step_count % 11 == 0:

            action = self.TOGGLE
            self.last_reason = "Attempt object interaction"

        elif self.step_count % 7 == 0:

            action = self.PICKUP
            self.last_reason = "Attempt object collection"

        # Default exploration policy.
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

            self.last_reason = "Environment exploration"

        if not self.action_space.contains(action):

            action = int(
                self.rng.integers(
                    self.action_space.start,
                    self.action_space.start
                    + self.action_space.n,
                )
            )

            self.last_reason = "Fallback action"

        return action

    def observe(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated=False,
        truncated=False,
    ):

        if self.memory_enabled:

            self.memory.store(
                observation,
                action,
                reward,
                next_observation,
                terminated,
                truncated,
            )

    def predict(self, observation, deterministic=False):

        return self.select_action(observation), None

    def get_info(self):

        return {
            "agent_name": "ReasoningAgent",
            "policy_type": "memory_assisted_exploration",
            "learning_enabled": False,
            "memory_enabled": self.memory_enabled,
            "steps": self.step_count,
            "last_reason": self.last_reason,
            "memory": self.memory.summary(),
            "seed": self.seed,
        }
