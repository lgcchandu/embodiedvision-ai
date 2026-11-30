"""
EmbodiedVision AI
Environmental memory for embodied agent research.

Stores observations, actions, rewards, and transition
history for memory-assisted decision-making.
"""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256

import numpy as np


@dataclass
class Experience:
    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool


class EnvironmentalMemory:
    """Bounded episodic memory for embodied agents."""

    def __init__(self, capacity=1000):

        if capacity <= 0:
            raise ValueError("Capacity must be positive.")

        self.capacity = capacity
        self.experiences = deque(maxlen=capacity)

    @staticmethod
    def extract_image(observation):

        if isinstance(observation, dict):
            observation = observation["image"]

        return np.asarray(observation).copy()

    @staticmethod
    def observation_key(observation):

        image = EnvironmentalMemory.extract_image(
            observation
        )

        return sha256(image.tobytes()).hexdigest()

    def store(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated=False,
        truncated=False,
    ):

        experience = Experience(
            observation=self.extract_image(observation),
            action=int(action),
            reward=float(reward),
            next_observation=self.extract_image(
                next_observation
            ),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )

        self.experiences.append(experience)

    def recent(self, count=10):
        """Retrieve the most recent experiences."""

        if count <= 0:
            return []

        return list(self.experiences)[-count:]

    def visit_count(self, observation):
        """Count matching visual observations in memory."""

        key = self.observation_key(observation)

        return sum(
            self.observation_key(item.observation) == key
            for item in self.experiences
        )

    def recent_reward(self, count=10):

        return sum(
            item.reward for item in self.recent(count)
        )

    def recent_actions(self, count=10):

        return [
            item.action for item in self.recent(count)
        ]

    def clear(self):

        self.experiences.clear()

    def summary(self):

        return {
            "capacity": self.capacity,
            "stored_experiences": len(self.experiences),
            "recent_reward": self.recent_reward(),
        }

    def __len__(self):

        return len(self.experiences)
