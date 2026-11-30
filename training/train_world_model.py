"""
Train and validate the action-conditioned world model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from models.world_model import WorldModel
from environments.gridworld import load_config
from training.train_ppo import set_random_seeds


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TransitionDataset(Dataset):

    def __init__(self, path):

        with np.load(path) as data:
            self.observations = data["observations"]
            self.actions = data["actions"]
            self.next_observations = data[
                "next_observations"
            ]
            self.episode_ids = data["episode_ids"]

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, index):

        observation = torch.from_numpy(
            self.observations[index]
        ).permute(2, 0, 1).float() / 255.0

        next_observation = torch.from_numpy(
            self.next_observations[index]
        ).permute(2, 0, 1).float() / 255.0

        action = torch.tensor(
            self.actions[index],
            dtype=torch.long,
        )

        return observation, action, next_observation


def run_epoch(model, loader, device, optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    prediction_error = 0.0
    persistence_error = 0.0
    sample_count = 0

    with torch.set_grad_enabled(training):

        for observations, actions, targets in loader:

            observations = observations.to(device)
            actions = actions.to(device)
            targets = targets.to(device)

            losses = model.compute_loss(
                observations,
                actions,
                targets,
            )

            if training:

                optimizer.zero_grad()
                losses["loss"].backward()
                optimizer.step()

            batch_size = observations.shape[0]

            total_loss += (
                losses["loss"].item() * batch_size
            )

            prediction_error += (
                losses["prediction_loss"].item()
                * batch_size
            )

            persistence_error += (
                (observations - targets)
                .square()
                .mean()
                .item()
                * batch_size
            )

            sample_count += batch_size

    return {
        "loss": total_loss / sample_count,
        "prediction_mse": (
            prediction_error / sample_count
        ),
        "persistence_mse": (
            persistence_error / sample_count
        ),
    }


def train(epochs=10, batch_size=32, seed=42):

    if epochs <= 0 or batch_size <= 0:
        raise ValueError(
            "Epochs and batch size must be positive."
        )

    config = load_config()
    settings = config["world_model"]

    set_random_seeds(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    dataset_dir = (
        PROJECT_ROOT / "datasets" / "processed"
    )

    train_data = TransitionDataset(
        dataset_dir / "transitions_train.npz"
    )

    validation_data = TransitionDataset(
        dataset_dir / "transitions_validation.npz"
    )

    overlap = np.intersect1d(
        train_data.episode_ids,
        validation_data.episode_ids,
    )

    if overlap.size:
        raise ValueError(
            "Training and validation seeds overlap."
        )

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
    )

    model = WorldModel(
        latent_dim=settings["latent_dim"],
        hidden_dim=settings["hidden_dim"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate"],
    )

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    results_dir = PROJECT_ROOT / "results"

    checkpoint_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    history = []
    best_validation_mse = float("inf")

    for epoch in range(epochs):

        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
        )

        validation_metrics = run_epoch(
            model,
            validation_loader,
            device,
        )

        record = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "validation": validation_metrics,
        }

        history.append(record)

        validation_mse = validation_metrics[
            "prediction_mse"
        ]

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train MSE: "
            f"{train_metrics['prediction_mse']:.6f} | "
            f"Validation MSE: {validation_mse:.6f}"
        )

        if validation_mse < best_validation_mse:

            best_validation_mse = validation_mse

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "configuration": settings,
                    "epoch": epoch + 1,
                    "seed": seed,
                },
                checkpoint_dir / "world_model_best.pt",
            )

    results = {
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "training_samples": len(train_data),
        "validation_samples": len(validation_data),
        "best_validation_mse": best_validation_mse,
        "configuration": settings,
        "history": history,
    }

    with open(
        results_dir / "world_model_training.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    print("World model training completed.")

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=10
    )

    parser.add_argument(
        "--batch-size", type=int, default=32
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
