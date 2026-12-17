"""Reads CAPTCHA images with a trained recognizer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from omnicaptcha.checkpoint import load_checkpoint
from omnicaptcha.device import resolve_device
from omnicaptcha.families import CaptchaFamily
from omnicaptcha.models import Recognizer

ImageSource = Image.Image | str | PathLike[str]


@dataclass(frozen=True, slots=True)
class Prediction:
    """The text read from one image.

    Attributes:
        text: Recognized characters.
        confidence: Probability the model assigns to this reading, in ``[0, 1]``.

    """

    text: str
    confidence: float


class CaptchaSolver:
    """A recognizer bundled with the preprocessing and charset of its family."""

    def __init__(self, model: Recognizer, family: CaptchaFamily, device: torch.device) -> None:
        """Wrap a trained model; it is moved to ``device`` and set to evaluation mode."""
        self.model = model.to(device).eval()
        self.family = family
        self.device = device

    @classmethod
    def from_checkpoint(cls, path: str | PathLike[str], device: str = "auto") -> CaptchaSolver:
        """Load a solver from a checkpoint written by ``omnicaptcha train``."""
        resolved = resolve_device(device)
        model, family = load_checkpoint(Path(path), resolved)
        return cls(model, family, resolved)

    def solve(self, image: ImageSource) -> Prediction:
        """Read a single image, given as a PIL image or a file path."""
        return self.solve_batch([image])[0]

    def solve_batch(self, images: Sequence[ImageSource]) -> list[Prediction]:
        """Read several images in one forward pass."""
        if not images:
            return []
        arrays = [self._load(image) for image in images]
        batch = torch.from_numpy(np.stack(arrays)).to(self.device)
        with torch.inference_mode():
            decoded = self.model.decode(self.model(batch))
        return [
            Prediction(self.family.charset.decode(item.indices), item.confidence)
            for item in decoded
        ]

    def _load(self, image: ImageSource) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
        if isinstance(image, Image.Image):
            return self.family.preprocessor(image)
        with Image.open(image) as opened:
            return self.family.preprocessor(opened)
