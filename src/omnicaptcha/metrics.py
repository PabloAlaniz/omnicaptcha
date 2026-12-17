"""Accuracy metrics for text recognition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class Metrics:
    """Aggregate recognition quality over a set of images.

    Attributes:
        count: Number of images scored.
        exact_match: Share of images whose text was read exactly.
        exact_match_ignoring_case: Same, treating upper and lower case as equal.
        character_error_rate: Total edit distance divided by total label length.

    """

    count: int
    exact_match: float
    exact_match_ignoring_case: float
    character_error_rate: float

    def to_dict(self) -> dict[str, float]:
        """Serialize to a plain dictionary."""
        return asdict(self)


def edit_distance(a: str, b: str) -> int:
    """Return the Levenshtein distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        previous = current
    return previous[-1]


def compute_metrics(predictions: Sequence[str], labels: Sequence[str]) -> Metrics:
    """Score predictions against their labels.

    Raises:
        ValueError: if the sequences differ in length or are empty.

    """
    if len(predictions) != len(labels):
        raise ValueError(f"Got {len(predictions)} predictions for {len(labels)} labels.")
    if not labels:
        raise ValueError("Cannot compute metrics over zero images.")

    exact = sum(p == t for p, t in zip(predictions, labels, strict=True))
    exact_ignoring_case = sum(
        p.lower() == t.lower() for p, t in zip(predictions, labels, strict=True)
    )
    distance = sum(edit_distance(p, t) for p, t in zip(predictions, labels, strict=True))
    label_chars = sum(len(t) for t in labels)

    return Metrics(
        count=len(labels),
        exact_match=exact / len(labels),
        exact_match_ignoring_case=exact_ignoring_case / len(labels),
        character_error_rate=distance / max(label_chars, 1),
    )
