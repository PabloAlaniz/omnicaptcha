"""Scores a recognizer on a labelled dataset."""

from __future__ import annotations

import torch

from omnicaptcha.data import CaptchaDataset
from omnicaptcha.metrics import Metrics, compute_metrics
from omnicaptcha.models import Recognizer


def predict_dataset(
    model: Recognizer,
    dataset: CaptchaDataset,
    device: torch.device,
    batch_size: int = 512,
) -> list[str]:
    """Return the text the model reads in every image, in dataset order."""
    charset = dataset.family.charset
    was_training = model.training
    model.eval()
    predictions: list[str] = []
    with torch.inference_mode():
        for batch in dataset.batches(batch_size, device):
            decoded = model.decode(model(batch.images))
            predictions += [charset.decode(item.indices) for item in decoded]
    model.train(was_training)
    return predictions


def evaluate(
    model: Recognizer,
    dataset: CaptchaDataset,
    device: torch.device,
    batch_size: int = 512,
) -> Metrics:
    """Compute recognition metrics of ``model`` over ``dataset``."""
    return compute_metrics(predict_dataset(model, dataset, device, batch_size), dataset.labels)
