"""
Generate action-conditioned transition datasets
from MiniGrid simulation environments.
"""

import argparse
from pathlib import Path

import numpy as np

from environments.gridworld import create_environment
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def generate_dataset(
    episodes=100,
    seed=42,
    split="train",
):
    """Collect simulated environment transitions."""

    if episodes <= 0:
        raise ValueError("Episodes must be positive.")

    env = create_environment(seed=seed)

    observations = []
    actions = []
    next_observations = []
    rewards = []
    terminals = []
    truncations = []
    episode_ids = []

    try:
        for episode in range(episodes):

            episode_seed = seed + episode

            observation, _ = env.reset(
                seed=episode_seed
            )

            agent_class = (
                RandomAgent
                if episode % 2 == 0
                else HeuristicAgent
            )

            agent = agent_class(
                env.action_space,
                seed=episode_seed,
            )

            terminated = False
            truncated = False

            while not (terminated or truncated):

                action = agent.select_action(
                    observation
                )

                next_obs, reward, terminated, truncated, _ = (
                    env.step(action)
                )

                observations.append(
                    observation["image"].copy()
                )

                actions.append(action)

                next_observations.append(
                    next_obs["image"].copy()
                )

                rewards.append(reward)
                terminals.append(terminated)
                truncations.append(truncated)
                episode_ids.append(episode_seed)

                observation = next_obs

            if (episode + 1) % 10 == 0:
                print(
                    f"Completed {episode + 1}"
                    f"/{episodes} episodes"
                )

    finally:
        env.close()

    output_dir = (
        PROJECT_ROOT / "datasets" / "processed"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / f"transitions_{split}.npz"
    )

    np.savez_compressed(
        output_path,
        observations=np.asarray(
            observations, dtype=np.uint8
        ),
        actions=np.asarray(
            actions, dtype=np.int64
        ),
        next_observations=np.asarray(
            next_observations, dtype=np.uint8
        ),
        rewards=np.asarray(
            rewards, dtype=np.float32
        ),
        terminals=np.asarray(
            terminals, dtype=bool
        ),
        truncations=np.asarray(
            truncations, dtype=bool
        ),
        episode_ids=np.asarray(
            episode_ids, dtype=np.int64
        ),
    )

    print("Dataset saved:", output_path)
    print("Total transitions:", len(actions))
    print("Dataset split:", split)

    return output_path


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="train",
    )

    args = parser.parse_args()

    generate_dataset(
        episodes=args.episodes,
        seed=args.seed,
        split=args.split,
    )
