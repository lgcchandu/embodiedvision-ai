"""
Core unit and integration tests for EmbodiedVision AI.
"""

import numpy as np
import torch

from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.reasoning_agent import ReasoningAgent
from agents.memory import EnvironmentalMemory

from environments.gridworld import create_environment

from models.vision_encoder import validate_encoder
from models.world_model import validate_world_model
from models.text_encoder import validate_text_encoder
from models.multimodal import validate_multimodal_policy


def test_environment():

    env = create_environment(seed=42)

    try:

        observation, _ = env.reset(seed=42)

        assert observation["image"].shape == (
            56, 56, 3
        )

        assert observation["image"].dtype == np.uint8
        assert env.action_space.n == 7
        assert "mission" in observation

        next_obs, reward, terminated, truncated, _ = (
            env.step(0)
        )

        assert next_obs["image"].shape == (
            56, 56, 3
        )

    finally:

        env.close()


def test_random_agent_reproducibility():

    env = create_environment(seed=42)

    try:

        observation, _ = env.reset(seed=42)

        first = RandomAgent(
            env.action_space, seed=42
        )

        second = RandomAgent(
            env.action_space, seed=42
        )

        first_actions = [
            first.select_action(observation)
            for _ in range(20)
        ]

        second_actions = [
            second.select_action(observation)
            for _ in range(20)
        ]

        assert first_actions == second_actions

        assert all(
            env.action_space.contains(action)
            for action in first_actions
        )

    finally:

        env.close()


def test_heuristic_agent():

    env = create_environment(seed=42)

    try:

        observation, _ = env.reset(seed=42)

        agent = HeuristicAgent(
            env.action_space, seed=42
        )

        for _ in range(20):

            action = agent.select_action(
                observation
            )

            assert env.action_space.contains(action)

    finally:

        env.close()


def test_memory_capacity():

    memory = EnvironmentalMemory(capacity=3)

    observation = {
        "image": np.zeros(
            (56, 56, 3),
            dtype=np.uint8,
        )
    }

    for _ in range(5):

        memory.store(
            observation,
            0,
            0.0,
            observation,
        )

    assert len(memory) == 3
    assert memory.visit_count(observation) == 3

    memory.clear()

    assert len(memory) == 0


def test_memory_ablation():

    env = create_environment(seed=42)

    try:

        observation, _ = env.reset(seed=42)

        enabled = ReasoningAgent(
            env.action_space,
            memory_enabled=True,
        )

        disabled = ReasoningAgent(
            env.action_space,
            memory_enabled=False,
        )

        for agent in (enabled, disabled):

            agent.observe(
                observation,
                0,
                0.0,
                observation,
            )

        assert len(enabled.memory) == 1
        assert len(disabled.memory) == 0

    finally:

        env.close()


def test_vision_encoder():

    torch.set_num_threads(1)
    validate_encoder()


def test_world_model():

    torch.set_num_threads(1)
    validate_world_model()


def test_text_encoder():

    validate_text_encoder()


def test_multimodal_policy():

    validate_multimodal_policy()
