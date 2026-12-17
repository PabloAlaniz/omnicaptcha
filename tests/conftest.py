from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch

from omnicaptcha.data import CaptchaDataset
from omnicaptcha.families import SECURIMAGE
from omnicaptcha.negatives import write_negatives

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def securimage_dir() -> Path:
    """Eight real Securimage 3.6.6 images written by generators/securimage."""
    return FIXTURES / "securimage"


@pytest.fixture(scope="session")
def dataset(securimage_dir: Path) -> CaptchaDataset:
    return CaptchaDataset(securimage_dir, SECURIMAGE)


@pytest.fixture
def cpu() -> torch.device:
    return torch.device("cpu")


@pytest.fixture(scope="session")
def router_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A class directory tree: two real families plus synthetic negatives."""
    root = tmp_path_factory.mktemp("router")
    for name in ("securimage", "dchest"):
        shutil.copytree(FIXTURES / name, root / name)
    write_negatives(root / "other", 8, seed=0)
    return root
