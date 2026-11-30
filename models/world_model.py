"""
EmbodiedVision AI
Action-conditioned predictive world model.

Learns to predict future visual observations from
current RGB observations and discrete agent actions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vision_encoder import VisionEncoder


class WorldModel(nn.Module):
    """Lightweight action-conditioned world model."""

    def __init__(
        self,
        latent_dim=128,
        hidden_dim=256,
        num_actions=7,
        action_dim=32,
        image_size=56,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.num_actions = num_actions
        self.image_size = image_size

        self.encoder = VisionEncoder(
            input_channels=3,
            embedding_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=0.0,
        )

        self.action_encoder = nn.Embedding(
            num_actions,
            action_dim,
        )

        self.transition_model = nn.Sequential(
            nn.Linear(
                latent_dim + action_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.decoder_projection = nn.Sequential(
            nn.Linear(latent_dim, 128 * 7 * 7),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                128, 64, 4, 2, 1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                64, 32, 4, 2, 1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                32, 3, 4, 2, 1
            ),
            nn.Sigmoid(),
        )

    def predict_latent(self, latent, actions):
        """Predict the next latent state."""

        actions = actions.long().reshape(-1)

        action_embeddings = self.action_encoder(
            actions
        )

        combined = torch.cat(
            [latent, action_embeddings],
            dim=-1,
        )

        return latent + self.transition_model(
            combined
        )

    def decode(self, latent):
        """Reconstruct an RGB image from latent features."""

        features = self.decoder_projection(latent)

        features = features.reshape(
            -1, 128, 7, 7
        )

        images = self.decoder(features)

        if images.shape[-2:] != (
            self.image_size,
            self.image_size,
        ):
            images = F.interpolate(
                images,
                size=(
                    self.image_size,
                    self.image_size,
                ),
                mode="bilinear",
                align_corners=False,
            )

        return images

    def forward(self, observations, actions):
        """Predict the next visual observation."""

        latent = self.encoder(observations)

        next_latent = self.predict_latent(
            latent,
            actions,
        )

        predicted_image = self.decode(next_latent)

        return {
            "latent": latent,
            "next_latent": next_latent,
            "predicted_image": predicted_image,
        }

    def compute_loss(
        self,
        observations,
        actions,
        next_observations,
    ):
        """Compute prediction and reconstruction losses."""

        outputs = self.forward(
            observations,
            actions,
        )

        prediction_loss = F.mse_loss(
            outputs["predicted_image"],
            next_observations,
        )

        reconstructed = self.decode(
            outputs["latent"]
        )

        reconstruction_loss = F.mse_loss(
            reconstructed,
            observations,
        )

        total_loss = (
            prediction_loss
            + 0.5 * reconstruction_loss
        )

        return {
            "loss": total_loss,
            "prediction_loss": prediction_loss,
            "reconstruction_loss": reconstruction_loss,
        }

    @torch.no_grad()
    def rollout(self, observation, actions):
        """Predict multiple future visual observations."""

        was_training = self.training
        self.eval()

        try:
            latent = self.encoder(observation)
            predictions = []

            for action in actions:

                action_tensor = torch.full(
                    (latent.shape[0],),
                    int(action),
                    dtype=torch.long,
                    device=latent.device,
                )

                latent = self.predict_latent(
                    latent,
                    action_tensor,
                )

                predictions.append(
                    self.decode(latent)
                )

            return predictions

        finally:
            self.train(was_training)


def validate_world_model():
    """Run shape, loss, gradient and rollout checks."""

    torch.manual_seed(42)

    model = WorldModel()

    observations = torch.rand(4, 3, 56, 56)
    next_observations = torch.rand(4, 3, 56, 56)

    actions = torch.tensor([0, 1, 2, 3])

    outputs = model(observations, actions)

    assert outputs["predicted_image"].shape == (
        4, 3, 56, 56
    )

    losses = model.compute_loss(
        observations,
        actions,
        next_observations,
    )

    assert torch.isfinite(losses["loss"])

    losses["loss"].backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    predictions = model.rollout(
        observations[:1],
        [0, 2, 2, 1, 5],
    )

    assert len(predictions) == 5

    assert all(
        prediction.shape == (1, 3, 56, 56)
        for prediction in predictions
    )

    print("World model validation: PASSED")
    print("Output shape:", outputs[
        "predicted_image"
    ].shape)
    print("Synthetic loss:", losses["loss"].item())
    print("Rollout horizon:", len(predictions))


if __name__ == "__main__":
    validate_world_model()
