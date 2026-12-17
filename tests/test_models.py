from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from omnicaptcha.families import SECURIMAGE
from omnicaptcha.models import (
    ARCHITECTURES,
    CTCRecognizer,
    MultiHeadCNN,
    build_model,
    default_model,
)

CLASSES = len(SECURIMAGE.charset)


@pytest.mark.parametrize("architecture", sorted(ARCHITECTURES))
def test_forward_loss_and_decode(architecture: str) -> None:
    torch.manual_seed(0)
    model = default_model(architecture, SECURIMAGE)
    images = torch.rand(3, 1, 48, 176) - 0.5
    targets = torch.randint(0, CLASSES, (3, 6))
    lengths = torch.full((3,), 6)

    logits = model(images)
    loss = model.loss(logits, targets, lengths)
    loss.backward()  # type: ignore[no-untyped-call]

    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)

    decoded = model.eval().decode(logits.detach())
    assert len(decoded) == 3
    for item in decoded:
        assert all(0 <= index < CLASSES for index in item.indices)
        assert 0.0 <= item.confidence <= 1.0


@pytest.mark.parametrize("architecture", sorted(ARCHITECTURES))
def test_config_rebuilds_the_same_model(architecture: str) -> None:
    model = default_model(architecture, SECURIMAGE)
    rebuilt = build_model(architecture, model.config)
    rebuilt.load_state_dict(model.state_dict())
    assert rebuilt.config == model.config


def test_multihead_shapes_and_fixed_length() -> None:
    model = MultiHeadCNN(num_classes=CLASSES, num_chars=6, input_size=(48, 176))
    logits = model(torch.zeros(2, 1, 48, 176))
    assert logits.shape == (2, 6, CLASSES)
    assert len(model.decode(logits)[0].indices) == 6

    with pytest.raises(ValueError, match="exactly 6 chars"):
        model.loss(logits, torch.zeros(2, 5, dtype=torch.long), torch.full((2,), 5))


def test_multihead_needs_a_fixed_code_length() -> None:
    variable = replace(SECURIMAGE, code_length=None)
    with pytest.raises(ValueError, match="variable-length"):
        default_model(MultiHeadCNN.architecture, variable)
    assert isinstance(default_model(CTCRecognizer.architecture, variable), CTCRecognizer)


def test_ctc_accepts_any_width() -> None:
    model = CTCRecognizer(num_classes=CLASSES, input_height=48).eval()
    assert model(torch.zeros(1, 1, 48, 176)).shape == (1, 44, CLASSES + 1)
    assert model(torch.zeros(1, 1, 48, 240)).shape == (1, 60, CLASSES + 1)


def test_ctc_greedy_decoding_merges_repeats_and_drops_blanks() -> None:
    model = CTCRecognizer(num_classes=3, input_height=16)
    blank = model.blank
    # Path "0 0 _ 0 1 1 _ 2" reads as "0 0 1 2".
    path = [0, 0, blank, 0, 1, 1, blank, 2]
    logits = torch.full((1, len(path), 4), -20.0)
    for step, index in enumerate(path):
        logits[0, step, index] = 20.0

    decoded = model.decode(logits)[0]
    assert decoded.indices == [0, 0, 1, 2]
    assert decoded.confidence == pytest.approx(1.0)


def test_ctc_loss_handles_variable_length_targets() -> None:
    model = CTCRecognizer(num_classes=CLASSES, input_height=48)
    logits = model(torch.zeros(2, 1, 48, 176))
    targets = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]])
    assert torch.isfinite(model.loss(logits, targets, torch.tensor([4, 2])))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"input_height": 15}, "at least 16"), ({"input_height": 48, "d_model": 191}, "even")],
)
def test_ctc_rejects_invalid_sizes(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CTCRecognizer(num_classes=CLASSES, **kwargs)


def test_unknown_architecture() -> None:
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("nope", {})
    with pytest.raises(ValueError, match="Unknown architecture"):
        default_model("nope", SECURIMAGE)
