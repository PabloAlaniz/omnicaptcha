"""Self-describing model checkpoints in the safetensors format.

A checkpoint stores the weights plus everything needed to use them: the
architecture, its configuration and the CAPTCHA family. Safetensors files
contain only tensors and strings, so loading one never executes code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from omnicaptcha.families import CaptchaFamily
from omnicaptcha.models import Recognizer, build_model

FORMAT_VERSION = "1"


def save_checkpoint(
    path: Path,
    model: Recognizer,
    family: CaptchaFamily,
    extra: dict[str, Any] | None = None,
) -> None:
    """Write a model and its description to ``path``.

    Args:
        path: Destination file, conventionally ending in ``.safetensors``.
        model: Trained recognizer.
        family: CAPTCHA family the model reads.
        extra: Free-form provenance, such as training settings and metrics.

    """
    metadata = {
        "format_version": FORMAT_VERSION,
        "architecture": model.architecture,
        "config": json.dumps(model.config),
        "family": json.dumps(family.to_dict()),
        "extra": json.dumps(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()
    }
    save_file(state, str(path), metadata=metadata)


def read_metadata(path: Path) -> dict[str, Any]:
    """Return the decoded description stored in a checkpoint.

    Raises:
        ValueError: if the file was not written by :func:`save_checkpoint`.

    """
    with safe_open(str(path), framework="pt") as handle:
        raw: dict[str, str] | None = handle.metadata()
    if not raw or raw.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not an omnicaptcha checkpoint (format {FORMAT_VERSION}).")
    return {
        "architecture": raw["architecture"],
        "config": json.loads(raw["config"]),
        "family": json.loads(raw["family"]),
        "extra": json.loads(raw["extra"]),
    }


def load_checkpoint(
    path: Path, device: torch.device | str = "cpu"
) -> tuple[Recognizer, CaptchaFamily]:
    """Rebuild the model and CAPTCHA family stored at ``path``.

    The model is returned in evaluation mode on ``device``.
    """
    metadata = read_metadata(path)
    model = build_model(metadata["architecture"], metadata["config"])
    model.load_state_dict(load_file(str(path)))
    model.to(device).eval()
    return model, CaptchaFamily.from_dict(metadata["family"])
