# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "safetensors", "tensorflow>=2.16"]
# ///
"""Converts the 2018 TensorFlow baseline for Securimage to an omnicaptcha checkpoint.

The baseline is the checkpoint published with
https://github.com/sampritipanda/securimage_solver (MIT). Clone that
repository and point this script at its ``captcha_train`` directory:

    uv run scripts/convert_securimage_baseline.py \
        path/to/securimage_solver/captcha_train weights/securimage-baseline-2018.safetensors

The script is self-contained (PEP 723) so TensorFlow never becomes a
dependency of the package. The metadata it writes must match
``omnicaptcha.checkpoint``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from safetensors.numpy import save_file

CHARSET = "ABCDEFGHKLMNPRSTUVWYZabcdefghklmnprstuvwyz23456789"
NUM_CHARS = 6
INPUT_SIZE = (48, 176)
CHANNELS = 64
HIDDEN = 1024
# Feature map after four 2x2 poolings of a 48x176 image.
FEATURE_HEIGHT, FEATURE_WIDTH = 3, 11


def convert(checkpoint_dir: Path) -> dict[str, np.ndarray]:
    """Read the TensorFlow variables and lay them out as PyTorch expects."""
    reader = tf.train.load_checkpoint(str(checkpoint_dir))
    state: dict[str, np.ndarray] = {}

    # Convolutions: TensorFlow stores (height, width, in, out), PyTorch (out, in, height, width).
    for block, scope in enumerate(("conv1", "conv2", "conv3", "conv4")):
        layer = block * 3
        state[f"features.{layer}.weight"] = reader.get_tensor(f"{scope}/weights").transpose(
            3, 2, 0, 1
        )
        state[f"features.{layer}.bias"] = reader.get_tensor(f"{scope}/biases")

    # The dense layer was fed a feature map flattened as (height, width, channels);
    # PyTorch flattens (channels, height, width), so its input axis is reordered.
    dense = reader.get_tensor("local1/weights")
    dense = dense.reshape(FEATURE_HEIGHT, FEATURE_WIDTH, CHANNELS, HIDDEN)
    dense = dense.transpose(3, 2, 0, 1).reshape(HIDDEN, -1)
    state["classifier.1.weight"] = dense
    state["classifier.1.bias"] = reader.get_tensor("local1/biases")
    state["classifier.4.weight"] = reader.get_tensor("softmax_linear/weights").T
    state["classifier.4.bias"] = reader.get_tensor("softmax_linear/biases")

    return {name: np.ascontiguousarray(value, dtype=np.float32) for name, value in state.items()}


def main() -> int:
    """Convert the checkpoint named on the command line."""
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    checkpoint_dir, output = Path(sys.argv[1]), Path(sys.argv[2])

    metadata = {
        "format_version": "1",
        "architecture": "multihead-cnn",
        "config": json.dumps(
            {
                "num_classes": len(CHARSET),
                "num_chars": NUM_CHARS,
                "input_size": list(INPUT_SIZE),
                "channels": CHANNELS,
                "hidden": HIDDEN,
                "dropout": 0.5,
            }
        ),
        "family": json.dumps(
            {
                "name": "securimage",
                "charset": CHARSET,
                "preprocessor": {"source_size": [215, 80], "crop": [19, 16, 195, 64]},
                "code_length": NUM_CHARS,
                "case_sensitive": False,
            }
        ),
        "extra": json.dumps(
            {
                "source": "https://github.com/sampritipanda/securimage_solver",
                "source_checkpoint": "captcha-63000",
                "license": "MIT, Copyright (c) 2018 Sampriti Panda",
            }
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(convert(checkpoint_dir), str(output), metadata=metadata)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
