"""
EmbodiedVision AI
Convolutional visual perception encoder.

Converts RGB observations from simulated environments
into compact feature representations for downstream
reinforcement learning and multimodal reasoning.
"""

import numpy as np
import torch
import torch.nn as nn


class VisionEncoder(nn.Module):
    """CNN-based visual feature extraction model."""

    def __init__(
        self,
        input_channels=3,
        embedding_dim=128,
        hidden_dim=256,
        dropout=0.1,
    ):
        super().__init__()

        self.input_channels = input_channels
        self.embedding_dim = embedding_dim

        # Convolutional feature extraction
        self.feature_extractor = nn.Sequential(

            nn.Conv2d(
                input_channels, 32,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.Conv2d(
                64, 128,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Visual embedding projection
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, images):
        """Generate visual embeddings from image tensors."""

        if images.ndim != 4:
            raise ValueError(
                "Expected image tensor in BCHW format."
            )

        if images.shape[1] != self.input_channels:
            raise ValueError(
                "Unexpected number of image channels."
            )

        features = self.feature_extractor(images)
        embeddings = self.projection(features)

        return embeddings

    def preprocess(self, observation):
        """Convert a MiniGrid RGB observation into a tensor."""

        if isinstance(observation, dict):
            observation = observation["image"]

        image = np.asarray(observation)

        if image.ndim != 3:
            raise ValueError("Expected an HWC RGB image.")

        if image.shape[-1] != self.input_channels:
            raise ValueError("Unexpected image channels.")

        tensor = torch.from_numpy(
            np.ascontiguousarray(image)
        )

        if tensor.dtype == torch.uint8:
            tensor = tensor.float() / 255.0
        else:
            tensor = tensor.float()

        # Convert HWC to BCHW.
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)

        device = next(self.parameters()).device

        return tensor.to(device)

    @torch.no_grad()
    def encode(self, observation):
        """Generate an inference-time visual embedding."""

        was_training = self.training
        self.eval()

        try:
            tensor = self.preprocess(observation)
            return self.forward(tensor)
        finally:
            self.train(was_training)

    def count_parameters(self):
        """Count trainable model parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


def build_vision_encoder(config):
    """Initialize the encoder from experiment settings."""

    settings = config["vision_encoder"]

    return VisionEncoder(
        input_channels=settings["input_channels"],
        embedding_dim=settings["embedding_dim"],
        hidden_dim=settings["hidden_dim"],
        dropout=settings["dropout"],
    )


def validate_encoder():
    """Run a synthetic input and gradient smoke test."""

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = VisionEncoder().to(device)

    images = torch.rand(
        4, 3, 56, 56,
        device=device,
    )

    embeddings = model(images)

    assert embeddings.shape == (4, 128)
    assert torch.isfinite(embeddings).all()

    # Verify that gradients propagate through the model.
    loss = embeddings.square().mean()
    loss.backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # Verify RGB observation preprocessing.
    observation = {
        "image": np.zeros(
            (56, 56, 3),
            dtype=np.uint8,
        )
    }

    embedding = model.encode(observation)

    assert embedding.shape == (1, 128)

    print("EmbodiedVision AI - Vision Encoder")
    print("=" * 40)
    print("Device:", device)
    print("Input shape:", tuple(images.shape))
    print("Output shape:", tuple(embeddings.shape))
    print("Parameters:", model.count_parameters())
    print("Gradient validation: PASSED")
    print("Preprocessing validation: PASSED")


if __name__ == "__main__":
    validate_encoder()
