"""
EmbodiedVision AI
PPO reinforcement learning agent.

Integrates a custom PyTorch CNN vision encoder
with Stable-Baselines3 actor-critic learning.
"""

import torch

from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
)
from minigrid.wrappers import ImgObsWrapper

from models.vision_encoder import VisionEncoder
from environments.gridworld import (
    create_environment,
    load_config,
)


class PPOVisionExtractor(BaseFeaturesExtractor):
    """Custom visual feature extractor for PPO."""

    def __init__(
        self,
        observation_space,
        features_dim=128,
        hidden_dim=256,
        dropout=0.0,
    ):

        super().__init__(
            observation_space,
            features_dim,
        )

        self.encoder = VisionEncoder(
            input_channels=observation_space.shape[0],
            embedding_dim=features_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, observations):

        # Stable-Baselines3 normalizes image inputs.
        return self.encoder(observations)


def resolve_device(device):

    if device == "auto":
        return (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    return device


def create_ppo_environment(config_path, seed=None):
    """Create image-only environment for PPO."""

    env = create_environment(
        config_path=config_path,
        seed=seed,
    )

    return ImgObsWrapper(env)


def build_ppo_agent(config_path, seed=None):
    """Initialize a configurable PPO learning agent."""

    config = load_config(config_path)

    project = config["project"]
    training = config["training"]
    vision = config["vision_encoder"]

    if seed is None:
        seed = project["seed"]

    env = create_ppo_environment(
        config_path,
        seed,
    )

    policy_kwargs = {
        "features_extractor_class": PPOVisionExtractor,
        "features_extractor_kwargs": {
            "features_dim": vision["embedding_dim"],
            "hidden_dim": vision["hidden_dim"],
            "dropout": 0.0,
        },
        "net_arch": {
            "pi": [128, 64],
            "vf": [128, 64],
        },
        "normalize_images": True,
    }

    model = PPO(
        policy="CnnPolicy",
        env=env,
        learning_rate=training["learning_rate"],
        n_steps=training["n_steps"],
        batch_size=training["batch_size"],
        gamma=training["gamma"],
        gae_lambda=training["gae_lambda"],
        clip_range=training["clip_range"],
        ent_coef=training["entropy_coefficient"],
        policy_kwargs=policy_kwargs,
        seed=seed,
        device=resolve_device(project["device"]),
        tensorboard_log=(
            config["logging"]["log_dir"]
            if config["logging"]["tensorboard"]
            else None
        ),
        verbose=1,
    )

    return model
