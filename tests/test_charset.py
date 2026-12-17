from __future__ import annotations

import pytest

from omnicaptcha.charset import Charset


def test_encode_and_decode_are_inverse() -> None:
    charset = Charset("abc123")
    assert charset.encode("c1a") == [2, 3, 0]
    assert charset.decode([2, 3, 0]) == "c1a"
    assert len(charset) == 6


def test_encode_rejects_unknown_characters() -> None:
    with pytest.raises(ValueError, match="'z' is not in the charset"):
        Charset("abc").encode("az")


@pytest.mark.parametrize("chars", ["", "abca"])
def test_invalid_charsets_are_rejected(chars: str) -> None:
    with pytest.raises(ValueError):
        Charset(chars)
