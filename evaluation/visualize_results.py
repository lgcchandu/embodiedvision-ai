"""
Generate research figures from measured
EmbodiedVision AI experiment results.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def plot_agent_results():

    path = RESULTS_DIR / "agent_summary.csv"

    if not path.exists():
        print("Agent results not found.")
        return

    data = pd.read_csv(path)

    metrics = [
        (
            "success_rate",
            "Agent Success Rate",
            "Success rate",
        ),
        (
            "mean_reward",
            "Mean Cumulative Reward",
            "Reward",
        ),
        (
            "mean_episode_length",
            "Mean Episode Length",
            "Environment steps",
        ),
        (
            "mean_latency_ms",
            "Action Selection Latency",
            "Milliseconds",
        ),
    ]

    for metric, title, ylabel in metrics:

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            data["agent"],
            data[metric],
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)

        if metric == "success_rate":
            ax.set_ylim(0, 1)

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / f"{metric}.png",
            dpi=200,
        )

        plt.close(fig)


def plot_world_model_training():

    path = (
        RESULTS_DIR / "world_model_training.json"
    )

    if not path.exists():
        print("World model training results not found.")
        return

    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    history = data["history"]

    epochs = [
        record["epoch"] for record in history
    ]

    train_mse = [
        record["train"]["prediction_mse"]
        for record in history
    ]

    validation_mse = [
        record["validation"]["prediction_mse"]
        for record in history
    ]

    baseline_mse = [
        record["validation"]["persistence_mse"]
        for record in history
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        epochs, train_mse, label="Training MSE"
    )

    ax.plot(
        epochs, validation_mse, label="Validation MSE"
    )

    ax.plot(
        epochs,
        baseline_mse,
        linestyle="--",
        label="Persistence baseline",
    )

    ax.set_title("World Model Prediction Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean squared error")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "world_model_training.png",
        dpi=200,
    )

    plt.close(fig)


if __name__ == "__main__":

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_agent_results()
    plot_world_model_training()

    print("Visualization pipeline completed.")
