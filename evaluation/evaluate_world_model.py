"""
Evaluate world model predictions on held-out
simulation transitions.
"""

import json
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from models.world_model import WorldModel
from training.train_world_model import (
    TransitionDataset,
    run_epoch,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def evaluate_world_model(batch_size=32):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = (
        PROJECT_ROOT
        / "checkpoints"
        / "world_model_best.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            "Train the world model before evaluation."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    settings = checkpoint["configuration"]

    model = WorldModel(
        latent_dim=settings["latent_dim"],
        hidden_dim=settings["hidden_dim"],
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    dataset_dir = (
        PROJECT_ROOT / "datasets" / "processed"
    )

    test_data = TransitionDataset(
        dataset_dir / "transitions_test.npz"
    )

    for split in ("train", "validation"):

        reference = TransitionDataset(
            dataset_dir / f"transitions_{split}.npz"
        )

        overlap = np.intersect1d(
            reference.episode_ids,
            test_data.episode_ids,
        )

        if overlap.size:

            raise ValueError(
                f"Test seeds overlap with {split}."
            )

        del reference

    loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
    )

    metrics = run_epoch(
        model,
        loader,
        device,
    )

    model_mse = metrics["prediction_mse"]
    baseline_mse = metrics["persistence_mse"]

    improvement = (
        100 * (baseline_mse - model_mse)
        / baseline_mse
        if baseline_mse > 0
        else None
    )

    results = {
        "test_samples": len(test_data),
        "device": str(device),
        "prediction_mse": model_mse,
        "persistence_baseline_mse": baseline_mse,
        "relative_mse_improvement_percent": improvement,
        "checkpoint_epoch": checkpoint["epoch"],
    }

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    with open(
        results_dir / "world_model_test.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(results, file, indent=4)

    print(json.dumps(results, indent=4))

    return results


if __name__ == "__main__":

    evaluate_world_model()
