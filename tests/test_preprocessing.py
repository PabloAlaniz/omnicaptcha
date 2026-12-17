from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from omnicaptcha.families import FAMILIES, SECURIMAGE, CaptchaFamily, get_family
from omnicaptcha.preprocessing import Preprocessor


def test_crop_and_scaling() -> None:
    pixels = np.zeros((80, 215, 3), dtype=np.uint8)
    pixels[16:64, 19:195] = 255
    array = SECURIMAGE.preprocessor(Image.fromarray(pixels))

    assert array.shape == (1, 48, 176)
    assert array.dtype == np.float32
    assert np.all(array == 0.5)


def test_images_of_another_size_are_resized_first() -> None:
    array = SECURIMAGE.preprocessor(Image.new("RGB", (430, 160), "black"))
    assert array.shape == (1, 48, 176)
    assert np.all(array == -0.5)


def test_without_crop_the_whole_image_is_kept() -> None:
    preprocessor = Preprocessor(source_size=(20, 10))
    assert preprocessor.output_size == (10, 20)
    assert preprocessor(Image.new("L", (20, 10))).shape == (1, 10, 20)


def test_crop_must_fit_in_the_image() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        Preprocessor(source_size=(20, 10), crop=(0, 0, 21, 10))


def test_family_without_crop_round_trips_through_a_dict() -> None:
    uncropped = CaptchaFamily.from_dict(
        {**SECURIMAGE.to_dict(), "preprocessor": {"source_size": [215, 80], "crop": None}}
    )
    assert uncropped.preprocessor.crop is None


def test_family_lookup() -> None:
    assert get_family("securimage") is FAMILIES["securimage"]
    with pytest.raises(ValueError, match="Unknown CAPTCHA family 'nope'"):
        get_family("nope")
