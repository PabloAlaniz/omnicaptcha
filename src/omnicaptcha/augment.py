"""Batched geometric and photometric augmentation, run on the training device."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


@dataclass(frozen=True, slots=True)
class Augmentation:
    """Small random distortions that keep the text readable.

    Attributes:
        rotation: Maximum rotation in degrees.
        translation: Maximum shift as a fraction of the image size.
        scale: Maximum relative zoom in or out.
        noise: Standard deviation of the added Gaussian noise.

    """

    rotation: float = 3.0
    translation: float = 0.03
    scale: float = 0.05
    noise: float = 0.02

    def __call__(self, images: Tensor, generator: torch.Generator) -> Tensor:
        """Distort a ``(batch, 1, height, width)`` batch, each image differently."""
        batch, _, height, width = images.shape

        def uniform(limit: float) -> Tensor:
            return (torch.rand(batch, generator=generator) * 2 - 1) * limit

        angle = uniform(math.radians(self.rotation))
        zoom = 1 + uniform(self.scale)
        cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
        aspect = height / width

        # Affine maps in the normalized coordinates grid_sample works in; the
        # aspect terms keep the rotation rigid on non-square images.
        theta = torch.stack(
            [
                torch.stack([cos, -sin * aspect, uniform(2 * self.translation)], dim=1),
                torch.stack([sin / aspect, cos, uniform(2 * self.translation)], dim=1),
            ],
            dim=1,
        ).to(images.device)

        grid = F.affine_grid(theta, list(images.shape), align_corners=False)
        warped = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
        noise = torch.randn(images.shape, generator=generator).to(images.device) * self.noise
        return (warped + noise).clamp_(-0.5, 0.5)
