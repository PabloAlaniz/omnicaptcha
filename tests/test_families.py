"""Every registered family runs through the same pipeline, unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from omnicaptcha.checkpoint import load_checkpoint, save_checkpoint
from omnicaptcha.data import CaptchaDataset
from omnicaptcha.evaluate import evaluate
from omnicaptcha.families import FAMILIES, CaptchaFamily
from omnicaptcha.models import default_model
from omnicaptcha.train import BEST_CHECKPOINT, HISTORY_FILE, TrainConfig, train

from .conftest import FIXTURES

ALL_FAMILIES = sorted(FAMILIES)


@pytest.fixture(params=ALL_FAMILIES)
def family(request: pytest.FixtureRequest) -> CaptchaFamily:
    return FAMILIES[request.param]


def test_every_family_has_fixtures() -> None:
    assert sorted(path.name for path in FIXTURES.iterdir() if path.is_dir()) == ALL_FAMILIES


def test_family_round_trips_through_a_dict(family: CaptchaFamily) -> None:
    assert CaptchaFamily.from_dict(family.to_dict()) == family


def test_fixtures_match_the_family_description(family: CaptchaFamily) -> None:
    dataset = CaptchaDataset(FIXTURES / family.name, family)
    height, width = family.preprocessor.output_size

    assert dataset.pixels.shape == (8, height, width)
    assert all(set(label) <= set(family.charset.chars) for label in dataset.labels)
    if family.code_length is None:
        assert len(set(dataset.lengths.tolist())) > 1
    else:
        assert dataset.lengths.tolist() == [family.code_length] * 8


def test_generated_images_have_the_declared_size(family: CaptchaFamily) -> None:
    for path in sorted((FIXTURES / family.name).glob("*.png")):
        with Image.open(path) as image:
            assert image.size == family.preprocessor.source_size


def test_same_recipe_trains_every_family(
    family: CaptchaFamily, tmp_path: Path, cpu: torch.device
) -> None:
    dataset = CaptchaDataset(FIXTURES / family.name, family)
    config = TrainConfig(epochs=3, batch_size=4)
    _, best = train(family, dataset, dataset, config, tmp_path, cpu, log=lambda _: None)

    lines = (tmp_path / HISTORY_FILE).read_text().splitlines()
    history = [json.loads(line) for line in lines]
    assert len(history) == 3
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    model, loaded_family = load_checkpoint(tmp_path / BEST_CHECKPOINT, cpu)
    assert loaded_family == family
    assert evaluate(model, dataset, cpu) == best


def test_one_model_reads_images_of_any_family_size(family: CaptchaFamily, tmp_path: Path) -> None:
    model = default_model("ctc-transformer", family).eval()
    height, width = family.preprocessor.output_size
    logits = model(torch.zeros(2, 1, height, width))

    assert logits.shape == (2, width // 4, len(family.charset) + 1)
    save_checkpoint(tmp_path / "model.safetensors", model, family)
    assert load_checkpoint(tmp_path / "model.safetensors")[1] == family
