"""Mapping between CAPTCHA characters and class indices."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Charset:
    """An ordered set of characters a CAPTCHA can contain.

    The position of each character is its class index.
    """

    chars: str
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the characters and build the reverse index."""
        if not self.chars:
            raise ValueError("A charset needs at least one character.")
        if len(set(self.chars)) != len(self.chars):
            raise ValueError(f"Charset contains repeated characters: {self.chars!r}")
        object.__setattr__(self, "_index", {char: i for i, char in enumerate(self.chars)})

    def __len__(self) -> int:
        """Return the number of classes."""
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """Convert text to class indices.

        Raises:
            ValueError: if the text has a character outside the charset.

        """
        try:
            return [self._index[char] for char in text]
        except KeyError as error:
            raise ValueError(f"Character {error.args[0]!r} is not in the charset.") from None

    def decode(self, indices: Iterable[int]) -> str:
        """Convert class indices back to text."""
        return "".join(self.chars[i] for i in indices)
