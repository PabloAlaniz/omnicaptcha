"""Synthetic negatives for the family router.

The router learns to tell the known families apart and to reject anything else.
"Anything else" needs examples too, so this module draws reproducible images
that look nothing like a trained family: plain noise, smooth gradients, random
shapes and undistorted text. They form the router's ``other`` class.

Everything is seeded, so ``write_negatives`` writes byte-for-byte the same files
on every machine, the same guarantee the CAPTCHA generators give.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont

# The router rescales everything to one size, so negatives are drawn at a spread
# of sizes around the range the real families use (150-240 wide, 40-80 tall).
MIN_SIZE = (120, 36)
MAX_SIZE = (260, 90)
KINDS = ("noise", "gradient", "shapes", "text")
TEXT_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "


def _size(rng: np.random.Generator) -> tuple[int, int]:
    width = int(rng.integers(MIN_SIZE[0], MAX_SIZE[0] + 1))
    height = int(rng.integers(MIN_SIZE[1], MAX_SIZE[1] + 1))
    return width, height


def _noise(rng: np.random.Generator, size: tuple[int, int]) -> Image.Image:
    width, height = size
    pixels: npt.NDArray[np.uint8] = rng.integers(0, 256, (height, width), dtype=np.uint8)
    return Image.fromarray(pixels, mode="L")


def _gradient(rng: np.random.Generator, size: tuple[int, int]) -> Image.Image:
    width, height = size
    low, high = sorted(int(v) for v in rng.integers(0, 256, 2))
    ramp = np.linspace(low, high, width, dtype=np.float32)
    if bool(rng.integers(0, 2)):
        ramp = ramp[::-1]
    pixels = np.tile(ramp, (height, 1)).astype(np.uint8)
    return Image.fromarray(pixels, mode="L")


def _shapes(rng: np.random.Generator, size: tuple[int, int]) -> Image.Image:
    width, height = size
    image = Image.new("L", size, color=int(rng.integers(0, 256)))
    draw = ImageDraw.Draw(image)
    for _ in range(int(rng.integers(3, 9))):
        x0, x1 = sorted(int(v) for v in rng.integers(0, width, 2))
        y0, y1 = sorted(int(v) for v in rng.integers(0, height, 2))
        fill = int(rng.integers(0, 256))
        box = (x0, y0, x1 + 1, y1 + 1)
        if bool(rng.integers(0, 2)):
            draw.rectangle(box, fill=fill)
        else:
            draw.ellipse(box, fill=fill)
    return image


def _text(rng: np.random.Generator, size: tuple[int, int]) -> Image.Image:
    height = size[1]
    image = Image.new("L", size, color=int(rng.integers(200, 256)))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    length = int(rng.integers(3, 8))
    text = "".join(TEXT_ALPHABET[int(i)] for i in rng.integers(0, len(TEXT_ALPHABET), length))
    draw.text((4, max(0, height // 2 - 4)), text, fill=int(rng.integers(0, 80)), font=font)
    return image


def negative(rng: np.random.Generator) -> Image.Image:
    """Draw one grayscale negative image of a random kind and size."""
    size = _size(rng)
    kind = KINDS[int(rng.integers(0, len(KINDS)))]
    if kind == "noise":
        return _noise(rng, size)
    if kind == "gradient":
        return _gradient(rng, size)
    if kind == "shapes":
        return _shapes(rng, size)
    return _text(rng, size)


def write_negatives(out_dir: Path, count: int, seed: int = 0) -> list[Path]:
    """Write ``count`` negative PNGs to ``out_dir`` and return their paths.

    The images are named ``%07d.png`` and are fully determined by ``(count,
    seed)``, so two runs with the same arguments produce identical files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    for index in range(count):
        path = out_dir / f"{index:07d}.png"
        negative(rng).save(path)
        paths.append(path)
    return paths
