"""Common interface of every recognizer architecture."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, NamedTuple

from torch import Tensor, nn


class Decoded(NamedTuple):
    """One decoded prediction.

    Attributes:
        indices: Class indices of the recognized characters.
        confidence: Probability the model assigns to this reading, in ``[0, 1]``.

    """

    indices: list[int]
    confidence: float


class Recognizer(nn.Module, ABC):
    """A model that reads the text in a batch of CAPTCHA images.

    Each architecture owns its training loss and its decoding rule, so the
    training loop and the solver work with any of them.
    """

    architecture: ClassVar[str]

    @property
    @abstractmethod
    def config(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this model."""

    @abstractmethod
    def forward(self, images: Tensor) -> Tensor:
        """Map ``(batch, 1, height, width)`` images to raw logits."""

    @abstractmethod
    def loss(self, logits: Tensor, targets: Tensor, lengths: Tensor) -> Tensor:
        """Compute the training loss.

        Args:
            logits: Output of :meth:`forward`.
            targets: ``(batch, max_length)`` class indices, padded with zeros.
            lengths: ``(batch,)`` true length of each target.

        """

    @abstractmethod
    def decode(self, logits: Tensor) -> list[Decoded]:
        """Turn logits into one prediction per image."""
