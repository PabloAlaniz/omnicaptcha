"""Generates labelled images with the ``captcha`` library (lepture/captcha).

Usage: python generate.py --count=1000 --out=/data [--seed=42]

The library draws whatever text it is given, so this script fixes the
configuration of the family: 160x60 images, the bundled font, and four to six
characters out of digits and upper-case letters.

Each image is written as "<index>_<code>.png" and listed in "labels.csv"
(columns: filename,label) inside the output directory.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import captcha.image
from captcha.image import ImageCaptcha

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MIN_LENGTH = 4
MAX_LENGTH = 6


class SeededSecrets:
    """Stands in for the ``secrets`` module so a seed fixes every image.

    The library takes its randomness from the operating system, which is the
    right choice in production and makes a dataset impossible to reproduce.
    """

    def __init__(self, seed: int) -> None:
        """Expose the three functions the library calls, backed by one seed."""
        self._random = random.Random(seed)
        self.choice = self._random.choice
        self.randbelow = self._random.randrange
        self.randbits = self._random.getrandbits


def main() -> None:
    """Write the images and their labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    captcha.image.secrets = SeededSecrets(args.seed)
    codes = random.Random(f"codes-{args.seed}")
    generator = ImageCaptcha()

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        labels = csv.writer(handle, lineterminator="\n")
        labels.writerow(["filename", "label"])
        for index in range(args.count):
            code = "".join(codes.choices(CHARSET, k=codes.randint(MIN_LENGTH, MAX_LENGTH)))
            filename = f"{index:07d}_{code}.png"
            generator.write(code, str(args.out / filename))
            labels.writerow([filename, code])


if __name__ == "__main__":
    main()
