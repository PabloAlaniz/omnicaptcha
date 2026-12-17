"""Recognizer architectures."""

from __future__ import annotations

from typing import Any

from omnicaptcha.families import CaptchaFamily
from omnicaptcha.models.base import Decoded, Recognizer
from omnicaptcha.models.ctc import CTCRecognizer
from omnicaptcha.models.multihead import MultiHeadCNN

ARCHITECTURES: dict[str, type[Recognizer]] = {
    cls.architecture: cls for cls in (MultiHeadCNN, CTCRecognizer)
}


def build_model(architecture: str, config: dict[str, Any]) -> Recognizer:
    """Instantiate an architecture from its saved configuration."""
    try:
        cls = ARCHITECTURES[architecture]
    except KeyError:
        known = ", ".join(sorted(ARCHITECTURES))
        raise ValueError(f"Unknown architecture {architecture!r}. Known: {known}.") from None
    arguments = {
        key: tuple(value) if isinstance(value, list) else value for key, value in config.items()
    }
    return cls(**arguments)


def default_model(architecture: str, family: CaptchaFamily) -> Recognizer:
    """Instantiate an architecture with default settings for a CAPTCHA family."""
    height, width = family.preprocessor.output_size
    if architecture == MultiHeadCNN.architecture:
        if family.code_length is None:
            raise ValueError(f"{architecture} cannot read variable-length CAPTCHAs.")
        return MultiHeadCNN(
            num_classes=len(family.charset),
            num_chars=family.code_length,
            input_size=(height, width),
        )
    if architecture == CTCRecognizer.architecture:
        return CTCRecognizer(num_classes=len(family.charset), input_height=height)
    known = ", ".join(sorted(ARCHITECTURES))
    raise ValueError(f"Unknown architecture {architecture!r}. Known: {known}.")


__all__ = [
    "ARCHITECTURES",
    "CTCRecognizer",
    "Decoded",
    "MultiHeadCNN",
    "Recognizer",
    "build_model",
    "default_model",
]
