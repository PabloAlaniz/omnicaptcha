from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from omnicaptcha.router import (
    BEST_CHECKPOINT,
    HISTORY_FILE,
    OTHER_CLASS,
    Router,
    RouterDataset,
    RouterModel,
    read_router_metadata,
    save_router,
    train_router,
)


def test_router_dataset_groups_images_by_class(router_root: Path) -> None:
    roots = {name: router_root / name for name in ("securimage", "dchest", "other")}
    dataset = RouterDataset(roots)
    assert dataset.class_names == ["dchest", "other", "securimage"]
    assert len(dataset) == 24
    images, targets = next(dataset.batches(8, torch.device("cpu")))
    assert images.shape == (8, 1, 64, 192)
    assert targets.shape == (8,)
    assert dataset.num_batches(8) == 3


def test_router_dataset_limit_per_class(router_root: Path) -> None:
    roots = {name: router_root / name for name in ("securimage", "other")}
    dataset = RouterDataset(roots, limit_per_class=3)
    assert len(dataset) == 6


def test_router_dataset_rejects_empty_class(router_root: Path, tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="class 'empty'"):
        RouterDataset({"empty": tmp_path / "empty", "other": router_root / "other"})


def test_router_model_forward_shape(cpu: torch.device) -> None:
    model = RouterModel(num_classes=3).eval()
    logits = model(torch.rand(5, 1, 64, 192) - 0.5)
    assert logits.shape == (5, 3)


def test_router_checkpoint_round_trip(tmp_path: Path, cpu: torch.device) -> None:
    torch.manual_seed(0)
    model = RouterModel(num_classes=3).eval()
    path = tmp_path / "nested" / "router.safetensors"
    save_router(path, model, ["dchest", "other", "securimage"], 0.6, extra={"note": "test"})

    metadata = read_router_metadata(path)
    assert metadata["class_names"] == ["dchest", "other", "securimage"]
    assert metadata["threshold"] == 0.6
    assert metadata["extra"] == {"note": "test"}

    router = Router.from_checkpoint(path, device="cpu")
    images = torch.rand(2, 1, 64, 192) - 0.5
    assert router.class_names == ["dchest", "other", "securimage"]
    assert router.threshold == 0.6
    assert torch.equal(router.model(images), model(images))


def test_foreign_safetensors_files_are_not_routers(tmp_path: Path) -> None:
    path = tmp_path / "other.safetensors"
    save_file({"x": torch.zeros(1)}, str(path))
    with pytest.raises(ValueError, match="not an omnicaptcha router"):
        read_router_metadata(path)


def _fixed_router(classes: list[str], favour: int, threshold: float) -> Router:
    """A router whose output layer always favours one class, for testing the rule."""
    torch.manual_seed(0)
    model = RouterModel(num_classes=len(classes)).eval()
    _force_class(model, favour)
    return Router(model, classes, threshold, torch.device("cpu"))


def _force_class(model: RouterModel, favour: int) -> None:
    """Make the output layer always pick class ``favour``."""
    final = model.head[-1]
    assert isinstance(final, nn.Linear)
    with torch.no_grad():
        final.weight.zero_()
        final.bias.fill_(-10.0)
        final.bias[favour] = 10.0


def test_detect_accepts_a_confident_family(router_root: Path) -> None:
    router = _fixed_router(["securimage", OTHER_CLASS], favour=0, threshold=0.5)
    image = next((router_root / "securimage").glob("*.png"))
    detection = router.detect(image)
    assert detection.known
    assert detection.family == "securimage"
    assert detection.label == "securimage"
    assert detection.confidence >= 0.5


def test_detect_rejects_when_the_top_class_is_other(router_root: Path) -> None:
    router = _fixed_router(["securimage", OTHER_CLASS], favour=1, threshold=0.0)
    image = next((router_root / "securimage").glob("*.png"))
    detection = router.detect(image)
    assert not detection.known
    assert detection.family is None
    assert detection.label == OTHER_CLASS


def test_detect_rejects_below_threshold(router_root: Path) -> None:
    router = _fixed_router(["securimage", OTHER_CLASS], favour=0, threshold=2.0)
    with Image.open(next((router_root / "securimage").glob("*.png"))) as image:
        detection = router.detect(image)
    assert not detection.known
    assert detection.family is None
    assert detection.label == "securimage"


def test_detect_batch_empty() -> None:
    router = _fixed_router(["securimage", OTHER_CLASS], favour=0, threshold=0.5)
    assert router.detect_batch([]) == []


def test_train_router_writes_history_and_checkpoint(
    router_root: Path, tmp_path: Path, cpu: torch.device
) -> None:
    roots = {name: router_root / name for name in ("securimage", "dchest", "other")}
    train_set = RouterDataset(roots)
    lines: list[str] = []
    _, best = train_router(
        train_set, train_set, tmp_path, cpu, epochs=3, batch_size=8, log=lines.append
    )

    history = [json.loads(line) for line in (tmp_path / HISTORY_FILE).read_text().splitlines()]
    assert len(history) == len(lines) == 3
    assert 0.0 <= best.accuracy <= 1.0
    assert 0.0 <= best.reject_rate <= 1.0

    metadata = read_router_metadata(tmp_path / BEST_CHECKPOINT)
    assert metadata["class_names"] == train_set.class_names
    assert metadata["extra"]["train_images"] == 24


def test_train_router_is_reproducible(router_root: Path, tmp_path: Path, cpu: torch.device) -> None:
    roots = {name: router_root / name for name in ("securimage", "dchest", "other")}
    dataset = RouterDataset(roots)

    def run(name: str) -> list[float]:
        train_router(
            dataset, dataset, tmp_path / name, cpu, epochs=2, batch_size=8, log=lambda _: None
        )
        lines = (tmp_path / name / HISTORY_FILE).read_text().splitlines()
        return [json.loads(line)["train_loss"] for line in lines]

    assert run("a") == run("b")


def test_train_router_rejects_short_runs(
    router_root: Path, tmp_path: Path, cpu: torch.device
) -> None:
    dataset = RouterDataset({name: router_root / name for name in ("securimage", "other")})
    with pytest.raises(ValueError, match="at least 4"):
        train_router(dataset, dataset, tmp_path, cpu, epochs=1, batch_size=64)


def test_train_router_rejects_mismatched_classes(
    router_root: Path, tmp_path: Path, cpu: torch.device
) -> None:
    train_set = RouterDataset({name: router_root / name for name in ("securimage", "other")})
    val_set = RouterDataset({name: router_root / name for name in ("dchest", "other")})
    with pytest.raises(ValueError, match="different classes"):
        train_router(train_set, val_set, tmp_path, cpu, epochs=3, batch_size=8)
