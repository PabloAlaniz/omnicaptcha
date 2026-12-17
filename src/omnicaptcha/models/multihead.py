"""Fixed-length CNN with one softmax head per character position.

This is the architecture of the 2018 baseline: four convolution blocks and a
dense layer that predicts every position at once. It only works when all
CAPTCHAs have the same number of characters.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from omnicaptcha.models.base import Decoded, Recognizer


class MultiHeadCNN(Recognizer):
    """Convolutional network with ``num_chars`` classification heads."""

    architecture: ClassVar[str] = "multihead-cnn"

    def __init__(
        self,
        num_classes: int,
        num_chars: int,
        input_size: tuple[int, int],
        channels: int = 64,
        hidden: int = 1024,
        dropout: float = 0.5,
    ) -> None:
        """Build the network.

        Args:
            num_classes: Size of the charset.
            num_chars: Characters per image.
            input_size: ``(height, width)`` of the input images.
            channels: Filters in each convolution.
            hidden: Units in the dense layer.
            dropout: Dropout probability before the output layer.

        """
        super().__init__()
        self.num_classes = num_classes
        self.num_chars = num_chars
        self.input_size = (input_size[0], input_size[1])
        self.channels = channels
        self.hidden = hidden
        self.dropout = dropout

        layers: list[nn.Module] = []
        in_channels = 1
        height, width = self.input_size
        for _ in range(4):
            layers += [
                nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, ceil_mode=True),
            ]
            in_channels = channels
            height, width = -(-height // 2), -(-width // 2)
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * height * width, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_chars * num_classes),
        )

    @property
    def config(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this model."""
        return {
            "num_classes": self.num_classes,
            "num_chars": self.num_chars,
            "input_size": list(self.input_size),
            "channels": self.channels,
            "hidden": self.hidden,
            "dropout": self.dropout,
        }

    def forward(self, images: Tensor) -> Tensor:
        """Return logits of shape ``(batch, num_chars, num_classes)``."""
        logits: Tensor = self.classifier(self.features(images))
        return logits.view(-1, self.num_chars, self.num_classes)

    def loss(self, logits: Tensor, targets: Tensor, lengths: Tensor) -> Tensor:
        """Average cross-entropy over all character positions."""
        if targets.shape[1] != self.num_chars or bool((lengths != self.num_chars).any()):
            raise ValueError(f"{self.architecture} needs labels of exactly {self.num_chars} chars.")
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    def decode(self, logits: Tensor) -> list[Decoded]:
        """Take the most likely class at each position."""
        probabilities, indices = torch.softmax(logits.float(), dim=-1).max(dim=-1)
        confidences = probabilities.prod(dim=-1)
        return [
            Decoded(row, confidence)
            for row, confidence in zip(indices.tolist(), confidences.tolist(), strict=True)
        ]
