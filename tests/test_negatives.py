from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from omnicaptcha.negatives import (
    KINDS,
    MAX_SIZE,
    MIN_SIZE,
    _gradient,
    _noise,
    _shapes,
    _text,
    negative,
    write_negatives,
)


def test_write_negatives_is_deterministic(tmp_path: Path) -> None:
    a = write_negatives(tmp_path / "a", 12, seed=7)
    b = write_negatives(tmp_path / "b", 12, seed=7)
    assert [p.name for p in a] == [f"{i:07d}.png" for i in range(12)]
    assert len(a) == len(b) == 12
    for left, right in zip(a, b, strict=True):
        assert left.read_bytes() == right.read_bytes()


def test_a_different_seed_changes_the_images(tmp_path: Path) -> None:
    a = write_negatives(tmp_path / "a", 6, seed=0)
    b = write_negatives(tmp_path / "b", 6, seed=1)
    assert any(x.read_bytes() != y.read_bytes() for x, y in zip(a, b, strict=True))


def test_negatives_are_grayscale_and_within_the_size_range() -> None:
    rng = np.random.default_rng(0)
    for _ in range(40):
        image = negative(rng)
        assert image.mode == "L"
        assert MIN_SIZE[0] <= image.width <= MAX_SIZE[0]
        assert MIN_SIZE[1] <= image.height <= MAX_SIZE[1]


def test_every_kind_produces_an_image() -> None:
    rng = np.random.default_rng(1)
    size = (160, 60)
    drawers = {"noise": _noise, "gradient": _gradient, "shapes": _shapes, "text": _text}
    assert set(drawers) == set(KINDS)
    for drawer in drawers.values():
        image = drawer(rng, size)
        assert isinstance(image, Image.Image)
        assert image.size == size
