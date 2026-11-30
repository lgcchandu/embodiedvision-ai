"""
EmbodiedVision AI
Vision-language agent interface.

Connects multimodal neural policies to MiniGrid
observations and natural language missions.
"""

import torch

from models.multimodal import MultimodalPolicy
from models.text_encoder import MissionTokenizer


class MultimodalAgent:
    """Vision-language action selection agent."""

    def __init__(
        self,
        action_space,
        tokenizer,
        model,
        device="cpu",
        deterministic=True,
        trained=False,
    ):

        self.action_space = action_space
        self.tokenizer = tokenizer
        self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()

        self.deterministic = deterministic
        self.trained = trained
        self.step_count = 0

    def reset(self, seed=None):

        self.step_count = 0

        if seed is not None:
            torch.manual_seed(seed)

    def select_action(self, observation):

        self.step_count += 1

        image = self.model.vision_encoder.preprocess(
            observation
        )

        mission = observation.get(
            "mission", ""
        )

        tokens = self.tokenizer.encode_batch(
            [mission]
        ).to(self.device)

        actions = self.model.select_action(
            image,
            tokens,
            deterministic=self.deterministic,
        )

        action = int(actions.item())

        if not self.action_space.contains(action):

            raise ValueError(
                "Model produced an invalid action."
            )

        return action

    def predict(
        self,
        observation,
        deterministic=True,
    ):

        previous = self.deterministic
        self.deterministic = deterministic

        try:

            return self.select_action(
                observation
            ), None

        finally:

            self.deterministic = previous

    def get_info(self):

        return {
            "agent_name": "MultimodalAgent",
            "policy_type": "vision_language",
            "language_enabled": (
                self.model.language_enabled
            ),
            "trained": self.trained,
            "device": str(self.device),
            "steps": self.step_count,
        }


def build_multimodal_agent(
    action_space,
    training_missions,
    config,
    language_enabled=True,
    seed=42,
):

    torch.manual_seed(seed)

    tokenizer = MissionTokenizer().fit(
        training_missions
    )

    settings = config["multimodal"]

    model = MultimodalPolicy(
        vocab_size=len(tokenizer),
        vision_dim=config[
            "vision_encoder"
        ]["embedding_dim"],
        text_dim=settings[
            "text_embedding_dim"
        ],
        fusion_dim=settings["fusion_dim"],
        num_actions=action_space.n,
        language_enabled=language_enabled,
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    return MultimodalAgent(
        action_space=action_space,
        tokenizer=tokenizer,
        model=model,
        device=device,
        trained=False,
    )
