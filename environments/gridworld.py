"""
EmbodiedVision AI
Simulation environment for embodied intelligence research.

Provides reproducible MiniGrid environments for visual
perception, reinforcement learning, agentic planning,
and world model experiments.
"""

from pathlib import Path
from typing import Optional

import gymnasium as gym
import minigrid
import numpy as np
import yaml

from minigrid.wrappers import RGBImgPartialObsWrapper


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(config_path=DEFAULT_CONFIG):
    """Load research experiment configuration."""

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def create_environment(
    config_path=DEFAULT_CONFIG,
    seed: Optional[int] = None,
):
    """Create a configured MiniGrid simulation environment."""

    config = load_config(config_path)
    settings = config["environment"]

    if seed is None:
        seed = config["project"]["seed"]

    env = gym.make(
        settings["name"],
        max_steps=settings["max_steps"],
        render_mode=settings["render_mode"],
    )

    # Convert symbolic observations into RGB images.
    # Retain language instructions for future multimodal work.
    env = RGBImgPartialObsWrapper(env)

    env.action_space.seed(seed)

    return env


def run_random_episode(
    config_path=DEFAULT_CONFIG,
    seed: Optional[int] = None,
):
    """Execute a random-policy episode for initial evaluation."""

    config = load_config(config_path)

    if seed is None:
        seed = config["project"]["seed"]

    env = create_environment(config_path, seed)

    try:
        observation, info = env.reset(seed=seed)

        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False

        print("Environment:", config["environment"]["name"])
        print("Mission:", observation.get("mission"))
        print("Image shape:", observation["image"].shape)
        print("Action space:", env.action_space)
        print("Random seed:", seed)

        while not (terminated or truncated):

            action = env.action_space.sample()

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += float(reward)
            steps += 1

        results = {
            "seed": seed,
            "total_reward": total_reward,
            "episode_length": steps,
            "success": bool(terminated and total_reward > 0),
            "terminated": terminated,
            "truncated": truncated,
        }

        print("\nEpisode Results")
        print("-" * 40)

        for key, value in results.items():
            print(f"{key}: {value}")

        return results

    finally:
        env.close()


def inspect_observation(config_path=DEFAULT_CONFIG):
    """Inspect visual and language observation components."""

    config = load_config(config_path)
    seed = config["project"]["seed"]

    env = create_environment(config_path, seed)

    try:
        observation, _ = env.reset(seed=seed)

        image = np.asarray(observation["image"])

        return {
            "image_shape": image.shape,
            "image_dtype": str(image.dtype),
            "mission": observation.get("mission"),
            "direction": observation.get("direction"),
            "number_of_actions": env.action_space.n,
        }

    finally:
        env.close()


if __name__ == "__main__":

    print("EmbodiedVision AI")
    print("Simulation Environment Validation")
    print("=" * 40)

    details = inspect_observation()

    for key, value in details.items():
        print(f"{key}: {value}")

    print("\nRunning random baseline episode...\n")

    run_random_episode()
