"""Turns a CAPTCHA image into the tensor a recognizer expects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from PIL import Image


@dataclass(frozen=True, slots=True)
class Preprocessor:
    """Grayscale conversion, optional crop and scaling to ``[-0.5, 0.5]``.

    Attributes:
        source_size: ``(width, height)`` the generator produces. Images of any
            other size are resized to it first.
        crop: ``(left, top, right, bottom)`` box applied after resizing, or
            ``None`` to keep the whole image.

    """

    source_size: tuple[int, int]
    crop: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        """Check that the crop box lies inside the source image."""
        if self.crop is None:
            return
        left, top, right, bottom = self.crop
        width, height = self.source_size
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Crop {self.crop} does not fit in an image of {self.source_size}.")

    @property
    def output_size(self) -> tuple[int, int]:
        """``(height, width)`` of the arrays this preprocessor returns."""
        if self.crop is None:
            width, height = self.source_size
            return height, width
        left, top, right, bottom = self.crop
        return bottom - top, right - left

    def to_uint8(self, image: Image.Image) -> npt.NDArray[np.uint8]:
        """Return the cropped grayscale image as a ``(height, width)`` array."""
        gray = image.convert("L")
        if gray.size != self.source_size:
            gray = gray.resize(self.source_size, Image.Resampling.BILINEAR)
        if self.crop is not None:
            gray = gray.crop(self.crop)
        return np.asarray(gray, dtype=np.uint8)

    @staticmethod
    def normalize(pixels: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        """Scale ``uint8`` pixels to ``float32`` in ``[-0.5, 0.5]``."""
        return pixels.astype(np.float32) / np.float32(255.0) - np.float32(0.5)

    def __call__(self, image: Image.Image) -> npt.NDArray[np.float32]:
        """Return a ``(1, height, width)`` array ready for a recognizer."""
        return self.normalize(self.to_uint8(image))[np.newaxis]
