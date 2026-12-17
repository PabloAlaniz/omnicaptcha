"""Identifies which family a CAPTCHA image comes from, or rejects it.

The recognizers read one family each; the router is the piece in front of them.
It is a small convolutional classifier over the known families plus an ``other``
class trained on synthetic negatives (see :mod:`omnicaptcha.negatives`). An image
is called *known* only when the top class is a family and its probability clears
a threshold, so a picture that belongs to no trained family is reported as
unknown instead of forced into the nearest one.

Everything the router needs to run -- the class names, the input size and the
threshold -- travels inside its checkpoint, the same self-describing safetensors
format the recognizers use.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from omnicaptcha.device import resolve_device
from omnicaptcha.preprocessing import Preprocessor

FORMAT_VERSION = "1"
OTHER_CLASS = "other"
DEFAULT_THRESHOLD = 0.5
MIN_STEPS = 4
BEST_CHECKPOINT = "router.safetensors"
HISTORY_FILE = "history.jsonl"

# Every family is drawn at its own size; the router resizes them all to one
# canonical grayscale frame before it looks at them.
ROUTER_PREPROCESSOR = Preprocessor(source_size=(192, 64))

ImageSource = Image.Image | str | PathLike[str]


class RouterModel(nn.Module):
    """Convolutional classifier over the known families and ``other``."""

    def __init__(
        self,
        num_classes: int,
        input_size: tuple[int, int] = (64, 192),
        channels: int = 48,
    ) -> None:
        """Build the network.

        Args:
            num_classes: Number of output classes (families plus ``other``).
            input_size: ``(height, width)`` of the input images.
            channels: Filters in each convolution block.

        """
        super().__init__()
        self.num_classes = num_classes
        self.input_size = (input_size[0], input_size[1])
        self.channels = channels

        layers: list[nn.Module] = []
        in_channels = 1
        for _ in range(4):
            layers += [
                nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, ceil_mode=True),
            ]
            in_channels = channels
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(channels, num_classes),
        )

    @property
    def config(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this model."""
        return {
            "num_classes": self.num_classes,
            "input_size": list(self.input_size),
            "channels": self.channels,
        }

    def forward(self, images: Tensor) -> Tensor:
        """Map ``(batch, 1, height, width)`` images to ``(batch, num_classes)`` logits."""
        features: Tensor = self.features(images)
        logits: Tensor = self.head(features)
        return logits


@dataclass(frozen=True, slots=True)
class Detection:
    """What the router makes of one image.

    Attributes:
        label: Top class, which may be a family name or ``other``.
        family: The family name when the image is recognized, else ``None``.
        confidence: Probability of the top class, in ``[0, 1]``.
        known: Whether the image was assigned to a trained family.

    """

    label: str
    family: str | None
    confidence: float
    known: bool


@dataclass(frozen=True, slots=True)
class RouterMetrics:
    """How well the router sorts a labelled validation set.

    Attributes:
        count: Number of images scored.
        accuracy: Share of images whose class (family or ``other``) was correct.
        known_accuracy: Accuracy over the family images alone.
        reject_rate: Share of the ``other`` images correctly called unknown.

    """

    count: int
    accuracy: float
    known_accuracy: float
    reject_rate: float

    def to_dict(self) -> dict[str, float]:
        """Serialize to a plain dictionary."""
        return asdict(self)


class RouterDataset:
    """Images grouped by class, preprocessed to the router's canonical size.

    Each class maps to one directory; every ``*.png`` under it (searched
    recursively, so the generators' ``shard-NN`` layout works) is an example of
    that class. The text labels the recognizers use are ignored here: the only
    label is the class the directory stands for.
    """

    def __init__(
        self,
        roots: Mapping[str, Path],
        preprocessor: Preprocessor = ROUTER_PREPROCESSOR,
        limit_per_class: int | None = None,
    ) -> None:
        """Load the images under each class directory.

        Args:
            roots: Map from class name to the directory holding its images.
            preprocessor: Shared image preparation; defaults to the router's.
            limit_per_class: Load only the first N images of each class.

        Raises:
            FileNotFoundError: if a class directory holds no PNG images.

        """
        self.class_names = sorted(roots)
        self.preprocessor = preprocessor
        index = {name: position for position, name in enumerate(self.class_names)}

        pixels: list[npt.NDArray[np.uint8]] = []
        targets: list[int] = []
        for name in self.class_names:
            files = sorted(roots[name].rglob("*.png"))
            if limit_per_class is not None:
                files = files[:limit_per_class]
            if not files:
                raise FileNotFoundError(f"No PNG images for class {name!r} under {roots[name]}.")
            for file in files:
                with Image.open(file) as image:
                    pixels.append(preprocessor.to_uint8(image))
                targets.append(index[name])

        self.pixels = torch.from_numpy(np.stack(pixels))
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.targets)

    def batches(
        self,
        batch_size: int,
        device: torch.device,
        shuffle: torch.Generator | None = None,
    ) -> Iterator[tuple[Tensor, Tensor]]:
        """Iterate over ``(images, targets)`` batches once."""
        order = (
            torch.arange(len(self))
            if shuffle is None
            else torch.randperm(len(self), generator=shuffle)
        )
        for start in range(0, len(self), batch_size):
            index = order[start : start + batch_size]
            images = self.pixels[index].to(device).float().div_(255.0).sub_(0.5).unsqueeze(1)
            yield images, self.targets[index].to(device)

    def num_batches(self, batch_size: int) -> int:
        """Return how many batches :meth:`batches` yields."""
        return -(-len(self) // batch_size)


def save_router(
    path: Path,
    model: RouterModel,
    class_names: Sequence[str],
    threshold: float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Write a router model and everything needed to use it to ``path``."""
    metadata = {
        "format_version": FORMAT_VERSION,
        "kind": "router",
        "config": json.dumps(model.config),
        "class_names": json.dumps(list(class_names)),
        "threshold": json.dumps(threshold),
        "preprocessor": json.dumps(asdict(ROUTER_PREPROCESSOR)),
        "extra": json.dumps(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()
    }
    save_file(state, str(path), metadata=metadata)


def read_router_metadata(path: Path) -> dict[str, Any]:
    """Return the description stored in a router checkpoint.

    Raises:
        ValueError: if the file is not a router checkpoint.

    """
    with safe_open(str(path), framework="pt") as handle:
        raw: dict[str, str] | None = handle.metadata()
    if not raw or raw.get("format_version") != FORMAT_VERSION or raw.get("kind") != "router":
        raise ValueError(f"{path} is not an omnicaptcha router (format {FORMAT_VERSION}).")
    return {
        "config": json.loads(raw["config"]),
        "class_names": json.loads(raw["class_names"]),
        "threshold": json.loads(raw["threshold"]),
        "extra": json.loads(raw["extra"]),
    }


class Router:
    """A trained router bundled with its preprocessing, labels and threshold."""

    def __init__(
        self,
        model: RouterModel,
        class_names: Sequence[str],
        threshold: float,
        device: torch.device,
        preprocessor: Preprocessor = ROUTER_PREPROCESSOR,
    ) -> None:
        """Wrap a trained model; it is moved to ``device`` and set to evaluation mode."""
        self.model = model.to(device).eval()
        self.class_names = list(class_names)
        self.threshold = threshold
        self.device = device
        self.preprocessor = preprocessor

    @classmethod
    def from_checkpoint(cls, path: str | PathLike[str], device: str = "auto") -> Router:
        """Load a router from a checkpoint written by :func:`save_router`."""
        resolved = resolve_device(device)
        metadata = read_router_metadata(Path(path))
        config = metadata["config"]
        size = config["input_size"]
        model = RouterModel(
            num_classes=int(config["num_classes"]),
            input_size=(int(size[0]), int(size[1])),
            channels=int(config["channels"]),
        )
        model.load_state_dict(load_file(str(path)))
        return cls(model, metadata["class_names"], metadata["threshold"], resolved)

    def detect(self, image: ImageSource) -> Detection:
        """Identify a single image, given as a PIL image or a file path."""
        return self.detect_batch([image])[0]

    def detect_batch(self, images: Sequence[ImageSource]) -> list[Detection]:
        """Identify several images in one forward pass."""
        if not images:
            return []
        arrays = [self._load(image) for image in images]
        batch = torch.from_numpy(np.stack(arrays)).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(batch).float(), dim=-1)
        confidences, indices = probabilities.max(dim=-1)
        detections: list[Detection] = []
        for index, confidence in zip(indices.tolist(), confidences.tolist(), strict=True):
            label = self.class_names[index]
            known = label != OTHER_CLASS and confidence >= self.threshold
            detections.append(
                Detection(
                    label=label,
                    family=label if known else None,
                    confidence=confidence,
                    known=known,
                )
            )
        return detections

    def _load(self, image: ImageSource) -> npt.NDArray[np.float32]:
        if isinstance(image, Image.Image):
            return self.preprocessor(image)
        with Image.open(image) as opened:
            return self.preprocessor(opened)


def _evaluate(
    model: RouterModel,
    dataset: RouterDataset,
    threshold: float,
    device: torch.device,
    batch_size: int = 512,
) -> RouterMetrics:
    names = dataset.class_names
    other_index = names.index(OTHER_CLASS) if OTHER_CLASS in names else -1
    was_training = model.training
    model.eval()
    correct = known_total = known_correct = other_total = other_rejected = 0
    with torch.inference_mode():
        for images, targets in dataset.batches(batch_size, device):
            probabilities = torch.softmax(model(images).float(), dim=-1)
            confidences, predictions = probabilities.max(dim=-1)
            rejected = (predictions == other_index) | (confidences < threshold)
            for target, prediction, is_rejected in zip(
                targets.tolist(), predictions.tolist(), rejected.tolist(), strict=True
            ):
                correct += int(prediction == target)
                if target == other_index:
                    other_total += 1
                    other_rejected += int(is_rejected)
                else:
                    known_total += 1
                    known_correct += int(prediction == target and not is_rejected)
    model.train(was_training)
    return RouterMetrics(
        count=len(dataset),
        accuracy=correct / max(len(dataset), 1),
        known_accuracy=known_correct / max(known_total, 1),
        reject_rate=other_rejected / max(other_total, 1),
    )


def train_router(
    train_set: RouterDataset,
    val_set: RouterDataset,
    out_dir: Path,
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    threshold: float = DEFAULT_THRESHOLD,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> tuple[RouterModel, RouterMetrics]:
    """Train the router and keep the checkpoint with the best validation accuracy.

    Writes ``router.safetensors`` and ``history.jsonl`` to ``out_dir``.

    Returns:
        The model at its last epoch and the best validation metrics.

    Raises:
        ValueError: if the two datasets disagree on the class names, or the run
            is too short for the learning-rate schedule.

    """
    if train_set.class_names != val_set.class_names:
        raise ValueError("Training and validation sets have different classes.")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = RouterModel(num_classes=len(train_set.class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = epochs * train_set.num_batches(batch_size)
    if total_steps < MIN_STEPS:
        raise ValueError(
            f"The run has {total_steps} optimization steps; the schedule needs at least "
            f"{MIN_STEPS}. Use more epochs, more images or a smaller batch."
        )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, total_steps=total_steps
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / HISTORY_FILE
    history_path.write_text("")
    best: RouterMetrics | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        running_loss, steps = 0.0, 0
        for images, targets in train_set.batches(batch_size, device, shuffle=generator):
            loss = nn.functional.cross_entropy(model(images), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            steps += 1

        metrics = _evaluate(model, val_set, threshold, device)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / steps,
            "seconds": round(time.perf_counter() - started, 1),
            **{f"val_{name}": value for name, value in metrics.to_dict().items()},
        }
        with history_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        log(
            f"epoch {epoch:>3}/{epochs}  loss {record['train_loss']:.4f}  "
            f"val acc {metrics.accuracy:.4f}  known {metrics.known_accuracy:.4f}  "
            f"reject {metrics.reject_rate:.4f}  ({record['seconds']}s)"
        )

        if best is None or metrics.accuracy > best.accuracy:
            best = metrics
            save_router(
                out_dir / BEST_CHECKPOINT,
                model,
                train_set.class_names,
                threshold,
                extra={
                    "epoch": epoch,
                    "train_images": len(train_set),
                    "validation": metrics.to_dict(),
                },
            )

    assert best is not None
    return model, best
