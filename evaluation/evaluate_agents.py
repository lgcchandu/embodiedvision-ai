"""
EmbodiedVision AI
Reproducible agent evaluation pipeline.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.reasoning_agent import ReasoningAgent
from environments.gridworld import create_environment


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_agent(name, action_space, seed):

    if name == "random":
        return RandomAgent(action_space, seed=seed)

    if name == "heuristic":
        return HeuristicAgent(action_space, seed=seed)

    if name in ("memory_enabled", "memory_disabled"):
        return ReasoningAgent(
            action_space,
            seed=seed,
            memory_enabled=(name == "memory_enabled"),
        )

    raise ValueError(f"Unknown agent: {name}")


def evaluate_episode(agent_name, seed):

    env = create_environment(seed=seed)

    try:

        observation, _ = env.reset(seed=seed)

        agent = build_agent(
            agent_name,
            env.action_space,
            seed,
        )

        agent.reset(seed=seed)

        total_reward = 0.0
        steps = 0
        latencies = []

        terminated = False
        truncated = False

        while not (terminated or truncated):

            start = time.perf_counter()

            action = agent.select_action(observation)

            latency = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(latency)

            next_obs, reward, terminated, truncated, _ = (
                env.step(action)
            )

            if hasattr(agent, "observe"):

                agent.observe(
                    observation,
                    action,
                    reward,
                    next_obs,
                    terminated,
                    truncated,
                )

            observation = next_obs

            total_reward += float(reward)
            steps += 1

        return {
            "agent": agent_name,
            "seed": seed,
            "success": int(
                terminated and total_reward > 0
            ),
            "cumulative_reward": total_reward,
            "episode_length": steps,
            "inference_latency_ms": float(
                np.mean(latencies)
            ),
            "terminated": terminated,
            "truncated": truncated,
        }

    finally:

        env.close()


def evaluate(episodes=100, seed=30000):

    if episodes <= 0:
        raise ValueError("Episodes must be positive.")

    agent_names = [
        "random",
        "heuristic",
        "memory_disabled",
        "memory_enabled",
    ]

    records = []

    for agent_name in agent_names:

        print(f"Evaluating {agent_name}...")

        for episode in range(episodes):

            result = evaluate_episode(
                agent_name,
                seed + episode,
            )

            records.append(result)

    dataframe = pd.DataFrame(records)

    summary = dataframe.groupby("agent").agg(
        episodes=("success", "count"),
        success_rate=("success", "mean"),
        mean_reward=("cumulative_reward", "mean"),
        reward_std=("cumulative_reward", "std"),
        mean_episode_length=("episode_length", "mean"),
        mean_latency_ms=("inference_latency_ms", "mean"),
    ).reset_index()

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    dataframe.to_csv(
        results_dir / "agent_episode_results.csv",
        index=False,
    )

    summary.to_csv(
        results_dir / "agent_summary.csv",
        index=False,
    )

    metadata = {
        "episodes_per_agent": episodes,
        "starting_seed": seed,
        "agents": agent_names,
        "total_episodes": len(records),
    }

    with open(
        results_dir / "evaluation_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    print(summary.to_string(index=False))

    return summary


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes", type=int, default=100
    )

    parser.add_argument(
        "--seed", type=int, default=30000
    )

    args = parser.parse_args()

    evaluate(
        episodes=args.episodes,
        seed=args.seed,
    )
