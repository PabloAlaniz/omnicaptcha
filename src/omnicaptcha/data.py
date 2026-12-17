"""Labelled CAPTCHA datasets held in memory.

A dataset is a directory tree with one or more ``labels.csv`` files (columns
``filename,label``) next to the images they describe, which is what the
generators under ``generators/`` write.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from torch import Tensor

from omnicaptcha.families import CaptchaFamily

LABELS_FILE = "labels.csv"


@dataclass(frozen=True, slots=True)
class Sample:
    """An image on disk and the text it shows."""

    path: Path
    label: str


@dataclass(frozen=True, slots=True)
class Batch:
    """A batch ready for a recognizer.

    Attributes:
        images: ``(batch, 1, height, width)`` floats in ``[-0.5, 0.5]``.
        targets: ``(batch, max_length)`` class indices, padded with zeros.
        lengths: ``(batch,)`` true length of each target.
        labels: The text of each image.

    """

    images: Tensor
    targets: Tensor
    lengths: Tensor
    labels: list[str]


def read_samples(root: Path) -> list[Sample]:
    """List every labelled image under ``root``, in a stable order.

    Raises:
        FileNotFoundError: if there is no ``labels.csv`` under ``root``.

    """
    label_files = sorted(root.rglob(LABELS_FILE))
    if not label_files:
        raise FileNotFoundError(f"No {LABELS_FILE} found under {root}.")

    samples: list[Sample] = []
    for label_file in label_files:
        with label_file.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                samples.append(Sample(label_file.parent / row["filename"], row["label"]))
    return samples


class CaptchaDataset:
    """Preprocessed images and encoded labels of one CAPTCHA family.

    Images are decoded once and kept as ``uint8``, between 6 and 19 KB each
    depending on the family, so epochs do not touch the disk.
    """

    def __init__(self, root: Path, family: CaptchaFamily, limit: int | None = None) -> None:
        """Load the dataset under ``root``.

        Args:
            root: Directory containing ``labels.csv`` files.
            family: CAPTCHA family the images belong to.
            limit: Load only the first ``limit`` images.

        """
        samples = read_samples(root)
        if limit is not None:
            samples = samples[:limit]
        self.family = family
        self.labels = [sample.label for sample in samples]

        def load(sample: Sample) -> npt.NDArray[np.uint8]:
            with Image.open(sample.path) as image:
                return family.preprocessor.to_uint8(image)

        with ThreadPoolExecutor() as pool:
            pixels = list(pool.map(load, samples))
        self.pixels = torch.from_numpy(np.stack(pixels))

        encoded = [family.charset.encode(label) for label in self.labels]
        self.lengths = torch.tensor([len(indices) for indices in encoded], dtype=torch.long)
        self.targets = torch.zeros(len(encoded), int(self.lengths.max()), dtype=torch.long)
        for row, indices in enumerate(encoded):
            self.targets[row, : len(indices)] = torch.tensor(indices, dtype=torch.long)

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.labels)

    def batches(
        self,
        batch_size: int,
        device: torch.device,
        shuffle: torch.Generator | None = None,
    ) -> Iterator[Batch]:
        """Iterate over the dataset once.

        Args:
            batch_size: Images per batch; the last batch may be smaller.
            device: Where to place the tensors.
            shuffle: Random generator that sets the order, or ``None`` to keep
                the order on disk.

        """
        order = (
            torch.arange(len(self))
            if shuffle is None
            else torch.randperm(len(self), generator=shuffle)
        )
        for start in range(0, len(self), batch_size):
            index = order[start : start + batch_size]
            images = self.pixels[index].to(device).float().div_(255.0).sub_(0.5).unsqueeze(1)
            yield Batch(
                images=images,
                targets=self.targets[index].to(device),
                lengths=self.lengths[index].to(device),
                labels=[self.labels[i] for i in index.tolist()],
            )

    def num_batches(self, batch_size: int) -> int:
        """Return how many batches :meth:`batches` yields."""
        return -(-len(self) // batch_size)
