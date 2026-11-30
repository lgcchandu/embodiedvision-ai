"""
EmbodiedVision AI
Reproducible PPO training pipeline.

Supports configurable training, seeded experiments,
model checkpointing, and experiment metadata.
"""

import argparse
import json
import random
import time

from pathlib import Path

import numpy as np
import torch

from agents.ppo_agent import build_ppo_agent
from environments.gridworld import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "default.yaml"
)


def set_random_seeds(seed, deterministic=True):
    """Configure experiment reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def train(config_path, timesteps=None, seed=None):

    config = load_config(config_path)

    if seed is None:
        seed = config["project"]["seed"]

    if timesteps is None:
        timesteps = config["training"]["total_timesteps"]

    if timesteps <= 0:
        raise ValueError("Timesteps must be positive.")

    set_random_seeds(
        seed,
        config["reproducibility"][
            "deterministic_training"
        ],
    )

    checkpoint_dir = (
        PROJECT_ROOT
        / config["logging"]["checkpoint_dir"]
    )

    results_dir = (
        PROJECT_ROOT
        / config["logging"]["results_dir"]
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("EmbodiedVision AI")
    print("PPO Reinforcement Learning")
    print("=" * 50)

    print("Environment:", config["environment"]["name"])
    print("Requested timesteps:", timesteps)
    print("Random seed:", seed)

    model = build_ppo_agent(
        config_path=config_path,
        seed=seed,
    )

    start_time = time.perf_counter()

    try:

        model.learn(
            total_timesteps=timesteps,
            progress_bar=False,
        )

        training_duration = (
            time.perf_counter() - start_time
        )

        model_path = (
            checkpoint_dir / f"ppo_seed_{seed}"
        )

        model.save(str(model_path))

        metadata = {
            "project": "EmbodiedVision AI",
            "algorithm": "PPO",
            "environment": config["environment"]["name"],
            "seed": seed,
            "requested_timesteps": timesteps,
            "actual_timesteps": model.num_timesteps,
            "training_duration_seconds": training_duration,
            "device": str(model.device),
            "checkpoint": str(
                model_path.relative_to(PROJECT_ROOT)
            ) + ".zip",
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "configuration": config,
        }

        metadata_path = (
            results_dir
            / f"ppo_training_seed_{seed}.json"
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(metadata, file, indent=4)

        print("\nTraining completed.")
        print("Model checkpoint:", model_path)
        print("Experiment metadata:", metadata_path)

        return metadata

    finally:

        env = model.get_env()

        if env is not None:
            env.close()


def main():

    parser = argparse.ArgumentParser(
        description="Train an embodied AI PPO agent."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    train(
        config_path=args.config,
        timesteps=args.timesteps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
