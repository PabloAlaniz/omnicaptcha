from __future__ import annotations

import pytest

from omnicaptcha.metrics import compute_metrics, edit_distance


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [("", "", 0), ("abc", "abc", 0), ("abc", "abd", 1), ("abc", "ab", 1), ("", "abc", 3),
     ("kitten", "sitting", 3)],
)  # fmt: skip
def test_edit_distance(a: str, b: str, expected: int) -> None:
    assert edit_distance(a, b) == expected
    assert edit_distance(b, a) == expected


def test_compute_metrics() -> None:
    metrics = compute_metrics(["abc", "ABC", "abd", "ab"], ["abc", "abc", "abc", "abc"])
    assert metrics.count == 4
    assert metrics.exact_match == 0.25
    assert metrics.exact_match_ignoring_case == 0.5
    # Distances: 0, 3 (all three differ in case), 1, 1 over 12 label characters.
    assert metrics.character_error_rate == pytest.approx(5 / 12)
    assert metrics.to_dict()["count"] == 4


def test_compute_metrics_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="1 predictions for 2 labels"):
        compute_metrics(["a"], ["a", "b"])
    with pytest.raises(ValueError, match="zero images"):
        compute_metrics([], [])
