"""
EmbodiedVision AI
Multimodal vision-language fusion architecture.

Combines visual perception and textual mission
representations for embodied action prediction.
"""

import torch
import torch.nn as nn

from models.vision_encoder import VisionEncoder
from models.text_encoder import (
    MissionTokenizer,
    TextEncoder,
)


class MultimodalPolicy(nn.Module):
    """Joint visual and language policy network."""

    def __init__(
        self,
        vocab_size,
        vision_dim=128,
        text_dim=128,
        fusion_dim=256,
        num_actions=7,
        language_enabled=True,
    ):
        super().__init__()

        self.language_enabled = language_enabled

        self.vision_encoder = VisionEncoder(
            embedding_dim=vision_dim,
            dropout=0.0,
        )

        self.text_encoder = TextEncoder(
            vocab_size=vocab_size,
            output_dim=text_dim,
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                vision_dim + text_dim,
                fusion_dim,
            ),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
        )

        self.policy_head = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

        self.value_head = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, images, mission_tokens):

        visual_features = self.vision_encoder(
            images
        )

        text_features = self.text_encoder(
            mission_tokens
        )

        if not self.language_enabled:

            text_features = torch.zeros_like(
                text_features
            )

        combined = torch.cat(
            [
                visual_features,
                text_features,
            ],
            dim=-1,
        )

        fused = self.fusion(combined)

        action_logits = self.policy_head(fused)

        state_value = self.value_head(fused)

        return {
            "visual_features": visual_features,
            "text_features": text_features,
            "fused_features": fused,
            "action_logits": action_logits,
            "state_value": state_value,
        }

    @torch.no_grad()
    def select_action(
        self,
        images,
        mission_tokens,
        deterministic=True,
    ):

        was_training = self.training
        self.eval()

        try:

            outputs = self.forward(
                images,
                mission_tokens,
            )

            logits = outputs["action_logits"]

            if deterministic:

                return logits.argmax(dim=-1)

            distribution = (
                torch.distributions.Categorical(
                    logits=logits
                )
            )

            return distribution.sample()

        finally:

            self.train(was_training)


def validate_multimodal_policy():

    torch.manual_seed(42)

    missions = [
        "use the key to open the door",
        "get to the green goal",
        "pick up the yellow key",
        "navigate to the goal",
    ]

    tokenizer = MissionTokenizer().fit(missions)

    model = MultimodalPolicy(
        vocab_size=len(tokenizer)
    )

    images = torch.rand(4, 3, 56, 56)

    tokens = tokenizer.encode_batch(missions)

    outputs = model(images, tokens)

    assert outputs["visual_features"].shape == (
        4, 128
    )

    assert outputs["text_features"].shape == (
        4, 128
    )

    assert outputs["fused_features"].shape == (
        4, 256
    )

    assert outputs["action_logits"].shape == (
        4, 7
    )

    assert outputs["state_value"].shape == (
        4, 1
    )

    actions = model.select_action(
        images,
        tokens,
    )

    assert actions.shape == (4,)

    loss = (
        outputs["action_logits"].square().mean()
        + outputs["state_value"].square().mean()
    )

    loss.backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # Validate language ablation.
    model.language_enabled = False

    ablated = model(images, tokens)

    assert torch.count_nonzero(
        ablated["text_features"]
    ).item() == 0

    print("Multimodal policy validation: PASSED")
    print("Visual embedding:", (4, 128))
    print("Text embedding:", (4, 128))
    print("Fused embedding:", (4, 256))
    print("Action logits:", (4, 7))
    print("Gradient validation: PASSED")
    print("Language ablation: PASSED")


if __name__ == "__main__":

    validate_multimodal_policy()
