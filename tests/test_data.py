from __future__ import annotations

from pathlib import Path

import pytest
import torch

from omnicaptcha.augment import Augmentation
from omnicaptcha.data import CaptchaDataset, read_samples
from omnicaptcha.families import FAMILIES, SECURIMAGE


def test_read_samples_finds_labels_recursively(securimage_dir: Path) -> None:
    samples = read_samples(securimage_dir.parent)
    assert len(samples) == 8 * len(FAMILIES)
    assert all(sample.path.is_file() for sample in samples)
    assert all(sample.path.stem.endswith(sample.label) for sample in samples)


def test_read_samples_without_labels(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"No labels\.csv"):
        read_samples(tmp_path)


def test_dataset_contents(dataset: CaptchaDataset) -> None:
    assert len(dataset) == 8
    assert dataset.pixels.shape == (8, 48, 176)
    assert dataset.pixels.dtype == torch.uint8
    assert dataset.targets.shape == (8, 6)
    assert SECURIMAGE.charset.decode(dataset.targets[0].tolist()) == dataset.labels[0]


def test_limit(securimage_dir: Path) -> None:
    assert len(CaptchaDataset(securimage_dir, SECURIMAGE, limit=3)) == 3


def test_batches_in_order(dataset: CaptchaDataset, cpu: torch.device) -> None:
    batches = list(dataset.batches(3, cpu))
    assert dataset.num_batches(3) == len(batches) == 3
    assert [len(batch.labels) for batch in batches] == [3, 3, 2]
    assert batches[0].images.shape == (3, 1, 48, 176)
    assert batches[0].images.min() >= -0.5
    assert batches[0].images.max() <= 0.5
    assert [label for batch in batches for label in batch.labels] == dataset.labels


def test_shuffling_is_reproducible(dataset: CaptchaDataset, cpu: torch.device) -> None:
    def order(seed: int) -> list[str]:
        generator = torch.Generator().manual_seed(seed)
        return [label for batch in dataset.batches(8, cpu, generator) for label in batch.labels]

    assert order(1) == order(1)
    assert order(1) != dataset.labels
    assert sorted(order(1)) == sorted(dataset.labels)


def test_augmentation(dataset: CaptchaDataset, cpu: torch.device) -> None:
    images = next(dataset.batches(8, cpu)).images

    def run(augmentation: Augmentation, seed: int) -> torch.Tensor:
        return augmentation(images, torch.Generator().manual_seed(seed))

    augmented = run(Augmentation(), 0)
    assert augmented.shape == images.shape
    assert augmented.min() >= -0.5
    assert augmented.max() <= 0.5
    assert not torch.equal(augmented, images)
    assert torch.equal(augmented, run(Augmentation(), 0))
    assert not torch.equal(augmented, run(Augmentation(), 1))

    identity = Augmentation(rotation=0, translation=0, scale=0, noise=0)
    assert torch.allclose(run(identity, 0), images, atol=1e-5)
