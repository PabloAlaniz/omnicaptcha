"""Convolutional backbone, Transformer encoder and a CTC head.

The backbone turns the image into a sequence of feature columns, the encoder
lets every column attend to the rest of the image, and Connectionist Temporal
Classification aligns that sequence with the text. Unlike a fixed set of
classification heads, it reads CAPTCHAs of any length and any width.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from omnicaptcha.models.base import Decoded, Recognizer


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with batch normalization and a skip connection."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Build the block; the skip path is projected when channels change."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut: nn.Module = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block."""
        out: Tensor = self.activation(self.body(x) + self.shortcut(x))
        return out


def sinusoidal_positions(length: int, dim: int, device: torch.device) -> Tensor:
    """Return fixed ``(length, dim)`` sine and cosine position encodings."""
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10_000.0) / dim)
    )
    encoding = torch.zeros(length, dim, device=device)
    encoding[:, 0::2] = torch.sin(position * frequency)
    encoding[:, 1::2] = torch.cos(position * frequency)
    return encoding


class CTCRecognizer(Recognizer):
    """Sequence recognizer trained with CTC.

    The backbone halves the height four times, rounding down, and the width
    twice, so the input must be at least 16 pixels high and the output has one
    time step for every four pixel columns.
    """

    architecture: ClassVar[str] = "ctc-transformer"

    def __init__(
        self,
        num_classes: int,
        input_height: int,
        widths: tuple[int, int, int, int] = (32, 64, 128, 192),
        d_model: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        """Build the network.

        Args:
            num_classes: Size of the charset. The CTC blank is added on top.
            input_height: Height of the input images, at least 16.
            widths: Channels of the four backbone stages.
            d_model: Width of the Transformer encoder.
            num_heads: Attention heads per encoder layer.
            num_layers: Encoder layers.
            dropout: Dropout probability inside the encoder.

        """
        super().__init__()
        if input_height < 16:
            raise ValueError(f"input_height must be at least 16, got {input_height}.")
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even, got {d_model}.")

        self.num_classes = num_classes
        self.input_height = input_height
        self.widths = (widths[0], widths[1], widths[2], widths[3])
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout

        pools: tuple[tuple[int, int], ...] = ((2, 2), (2, 2), (2, 1), (2, 1))
        stages: list[nn.Module] = []
        in_channels = 1
        for out_channels, pool in zip(self.widths, pools, strict=True):
            stages += [ResidualBlock(in_channels, out_channels), nn.MaxPool2d(pool)]
            in_channels = out_channels
        self.backbone = nn.Sequential(*stages)
        self.to_sequence = nn.Conv2d(in_channels, d_model, kernel_size=(input_height // 16, 1))

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.head = nn.Linear(d_model, num_classes + 1)

    @property
    def blank(self) -> int:
        """Index of the CTC blank symbol."""
        return self.num_classes

    @property
    def config(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this model."""
        return {
            "num_classes": self.num_classes,
            "input_height": self.input_height,
            "widths": list(self.widths),
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }

    def forward(self, images: Tensor) -> Tensor:
        """Return logits of shape ``(batch, time, num_classes + 1)``."""
        features = self.to_sequence(self.backbone(images)).squeeze(2).transpose(1, 2)
        features = features + sinusoidal_positions(
            features.shape[1], self.d_model, features.device
        ).to(features.dtype)
        logits: Tensor = self.head(self.encoder(features))
        return logits

    def loss(self, logits: Tensor, targets: Tensor, lengths: Tensor) -> Tensor:
        """CTC loss, averaged over the batch.

        The loss itself runs on the CPU: it is cheap, and not every
        accelerator backend implements it.
        """
        log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1).cpu()
        batch, time = logits.shape[0], logits.shape[1]
        input_lengths = torch.full((batch,), time, dtype=torch.long)
        return F.ctc_loss(
            log_probs,
            targets.cpu(),
            input_lengths,
            lengths.cpu(),
            blank=self.blank,
            zero_infinity=True,
        ).to(logits.device)

    def decode(self, logits: Tensor) -> list[Decoded]:
        """Greedy decoding: best class per step, merge repeats, drop blanks."""
        probabilities, indices = torch.softmax(logits.float(), dim=-1).max(dim=-1)
        confidences = probabilities.log().sum(dim=-1).exp()

        decoded: list[Decoded] = []
        for row, confidence in zip(indices.tolist(), confidences.tolist(), strict=True):
            chars: list[int] = []
            previous = self.blank
            for index in row:
                if index != previous and index != self.blank:
                    chars.append(index)
                previous = index
            decoded.append(Decoded(chars, confidence))
        return decoded
