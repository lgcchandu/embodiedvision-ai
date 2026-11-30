"""
EmbodiedVision AI
Natural language mission encoder.

Converts textual environment instructions into
fixed-dimensional representations using PyTorch.
"""

import re

import torch
import torch.nn as nn

from torch.nn.utils.rnn import pack_padded_sequence


class MissionTokenizer:
    """Lightweight tokenizer for simulation instructions."""

    PAD = 0
    UNK = 1

    def __init__(self, max_length=32):

        if max_length <= 0:
            raise ValueError("Maximum length must be positive.")

        self.max_length = max_length

        self.vocabulary = {
            "<pad>": self.PAD,
            "<unk>": self.UNK,
        }

    @staticmethod
    def tokenize(text):

        return re.findall(
            r"[a-z0-9]+",
            text.lower(),
        )

    def fit(self, missions):

        words = sorted({
            word
            for mission in missions
            for word in self.tokenize(mission)
        })

        for word in words:

            if word not in self.vocabulary:

                self.vocabulary[word] = len(
                    self.vocabulary
                )

        return self

    def encode(self, mission):

        tokens = self.tokenize(
            mission
        )[:self.max_length]

        ids = [
            self.vocabulary.get(token, self.UNK)
            for token in tokens
        ]

        if not ids:
            ids = [self.UNK]

        ids += [self.PAD] * (
            self.max_length - len(ids)
        )

        return ids

    def encode_batch(self, missions):

        return torch.tensor(
            [
                self.encode(mission)
                for mission in missions
            ],
            dtype=torch.long,
        )

    def __len__(self):

        return len(self.vocabulary)


class TextEncoder(nn.Module):
    """GRU-based mission representation encoder."""

    def __init__(
        self,
        vocab_size,
        embedding_dim=64,
        output_dim=128,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0,
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=output_dim,
            batch_first=True,
        )

    def forward(self, token_ids):

        lengths = (
            token_ids.ne(0)
            .sum(dim=1)
            .clamp(min=1)
            .cpu()
        )

        embeddings = self.embedding(token_ids)

        packed = pack_padded_sequence(
            embeddings,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )

        _, hidden = self.gru(packed)

        return hidden[-1]


def validate_text_encoder():

    torch.manual_seed(42)

    missions = [
        "use the key to open the door",
        "get to the green goal",
        "pick up the yellow key",
    ]

    tokenizer = MissionTokenizer().fit(missions)

    encoder = TextEncoder(
        vocab_size=len(tokenizer)
    )

    tokens = tokenizer.encode_batch(missions)

    embeddings = encoder(tokens)

    assert tokens.shape == (3, 32)
    assert embeddings.shape == (3, 128)
    assert torch.isfinite(embeddings).all()

    print("Text encoder validation: PASSED")
    print("Vocabulary size:", len(tokenizer))
    print("Token shape:", tokens.shape)
    print("Embedding shape:", embeddings.shape)


if __name__ == "__main__":

    validate_text_encoder()
