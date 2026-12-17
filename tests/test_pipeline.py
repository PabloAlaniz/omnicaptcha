"""End-to-end checks: train, save, load, evaluate and solve."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from omnicaptcha import CaptchaSolver
from omnicaptcha.checkpoint import load_checkpoint, read_metadata, save_checkpoint
from omnicaptcha.cli import class_dirs, main
from omnicaptcha.data import CaptchaDataset
from omnicaptcha.device import resolve_device
from omnicaptcha.evaluate import evaluate
from omnicaptcha.families import SECURIMAGE
from omnicaptcha.models import ARCHITECTURES, default_model
from omnicaptcha.router import OTHER_CLASS, RouterModel, save_router
from omnicaptcha.train import BEST_CHECKPOINT, HISTORY_FILE, TrainConfig, train


@pytest.mark.parametrize("architecture", sorted(ARCHITECTURES))
def test_checkpoint_round_trip(architecture: str, tmp_path: Path, cpu: torch.device) -> None:
    torch.manual_seed(0)
    model = default_model(architecture, SECURIMAGE).eval()
    path = tmp_path / "nested" / "model.safetensors"
    save_checkpoint(path, model, SECURIMAGE, extra={"note": "test"})

    loaded, family = load_checkpoint(path, cpu)
    images = torch.rand(2, 1, 48, 176) - 0.5

    assert family == SECURIMAGE
    assert not loaded.training
    assert torch.equal(loaded(images), model(images))
    assert read_metadata(path)["extra"] == {"note": "test"}


def test_foreign_safetensors_files_are_rejected(tmp_path: Path, cpu: torch.device) -> None:
    path = tmp_path / "other.safetensors"
    save_file({"x": torch.zeros(1)}, str(path))
    with pytest.raises(ValueError, match="not an omnicaptcha checkpoint"):
        load_checkpoint(path, cpu)


@pytest.mark.parametrize("architecture", sorted(ARCHITECTURES))
def test_training_writes_history_and_best_checkpoint(
    architecture: str, dataset: CaptchaDataset, tmp_path: Path, cpu: torch.device
) -> None:
    config = TrainConfig(architecture=architecture, epochs=5, batch_size=4, augment=False)
    lines: list[str] = []
    _, best = train(SECURIMAGE, dataset, dataset, config, tmp_path, cpu, log=lines.append)

    history = [json.loads(line) for line in (tmp_path / HISTORY_FILE).read_text().splitlines()]
    assert len(history) == len(lines) == 5
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    model, _ = load_checkpoint(tmp_path / BEST_CHECKPOINT, cpu)
    assert evaluate(model, dataset, cpu) == best
    assert read_metadata(tmp_path / BEST_CHECKPOINT)["extra"]["train_images"] == 8


def test_ctc_recognizer_can_memorize_a_tiny_dataset(
    dataset: CaptchaDataset, tmp_path: Path, cpu: torch.device
) -> None:
    config = TrainConfig(epochs=80, batch_size=8, learning_rate=2e-3, augment=False)
    _, best = train(SECURIMAGE, dataset, dataset, config, tmp_path, cpu, log=lambda _: None)
    assert best.exact_match == 1.0


def test_runs_too_short_for_the_schedule_are_rejected(
    dataset: CaptchaDataset, tmp_path: Path, cpu: torch.device
) -> None:
    with pytest.raises(ValueError, match="at least 4"):
        train(SECURIMAGE, dataset, dataset, TrainConfig(epochs=1, batch_size=8), tmp_path, cpu)


def test_training_is_reproducible(
    dataset: CaptchaDataset, tmp_path: Path, cpu: torch.device
) -> None:
    config = TrainConfig(epochs=2, batch_size=4)

    def run(name: str) -> list[float]:
        train(SECURIMAGE, dataset, dataset, config, tmp_path / name, cpu, log=lambda _: None)
        lines = (tmp_path / name / HISTORY_FILE).read_text().splitlines()
        return [json.loads(line)["train_loss"] for line in lines]

    assert run("a") == run("b")


def test_solver(securimage_dir: Path, tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    save_checkpoint(path, default_model("ctc-transformer", SECURIMAGE), SECURIMAGE)
    solver = CaptchaSolver.from_checkpoint(path, device="cpu")
    files = sorted(securimage_dir.glob("*.png"))

    from_paths = solver.solve_batch(files)
    with Image.open(files[0]) as image:
        from_image = solver.solve(image)

    assert len(from_paths) == 8
    assert from_image.text == from_paths[0].text
    assert from_image.confidence == pytest.approx(from_paths[0].confidence, rel=1e-4)
    assert solver.solve(str(files[0])).text == from_paths[0].text
    assert solver.solve_batch([]) == []


def _biased_router_checkpoint(path: Path, favour: int) -> None:
    torch.manual_seed(0)
    model = RouterModel(num_classes=2).eval()
    final = model.head[-1]
    assert isinstance(final, nn.Linear)
    with torch.no_grad():
        final.weight.zero_()
        final.bias.fill_(-10.0)
        final.bias[favour] = 10.0
    save_router(path, model, ["securimage", OTHER_CLASS], 0.5)


def test_class_dirs_requires_subdirectories(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no class subdirectories"):
        class_dirs(tmp_path)


def test_router_cli(router_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    negatives_dir = tmp_path / "neg"
    assert main(["negatives", str(negatives_dir), "5", "--seed", "3"]) == 0
    assert len(list(negatives_dir.glob("*.png"))) == 5

    run = tmp_path / "run"
    train_args = ["train-router", "--train", str(router_root), "--val", str(router_root)]
    train_args += ["--out", str(run), "--epochs", "3", "--batch-size", "8", "--device", "cpu"]
    assert main(train_args) == 0
    assert "accuracy" in json.loads(capsys.readouterr().out)

    image = str(next((router_root / "securimage").glob("*.png")))

    accepts = tmp_path / "accepts.safetensors"
    _biased_router_checkpoint(accepts, favour=0)
    assert main(["detect", str(accepts), image, "--device", "cpu"]) == 0
    path, name, confidence = capsys.readouterr().out.rstrip("\n").split("\t")
    assert path == image
    assert name == "securimage"
    assert 0.0 <= float(confidence) <= 1.0

    rejects = tmp_path / "rejects.safetensors"
    _biased_router_checkpoint(rejects, favour=1)
    collect = tmp_path / "novelties"
    assert main(["detect", str(rejects), image, "--collect", str(collect), "--device", "cpu"]) == 0
    assert capsys.readouterr().out.rstrip("\n").split("\t")[1] == "unknown"
    assert (collect / Path(image).name).exists()
    rows = (collect / "novelties.csv").read_text().splitlines()
    assert rows[0] == "filename,closest_class,confidence"
    assert len(rows) == 2


def test_resolve_device() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}


def test_cli(securimage_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "run"
    data = str(securimage_dir)
    train_args = ["train", "--family", "securimage", "--train", data, "--val", data]
    train_args += ["--out", str(run), "--epochs", "2", "--batch-size", "2", "--limit", "4"]
    assert main([*train_args, "--device", "cpu", "--no-augment"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 8

    weights = str(run / BEST_CHECKPOINT)

    assert main(["info", weights]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["architecture"] == "ctc-transformer"
    assert info["family"]["name"] == "securimage"
    assert info["extra"]["train_images"] == 4

    assert main(["evaluate", weights, data, "--device", "cpu"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 8

    image = str(next(securimage_dir.glob("*.png")))
    assert main(["solve", weights, image, "--device", "cpu"]) == 0
    path, _text, confidence = capsys.readouterr().out.rstrip("\n").split("\t")
    assert path == image
    assert 0.0 <= float(confidence) <= 1.0
