"""Training loop shared by every architecture."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from omnicaptcha.augment import Augmentation
from omnicaptcha.checkpoint import save_checkpoint
from omnicaptcha.data import CaptchaDataset
from omnicaptcha.evaluate import evaluate
from omnicaptcha.families import CaptchaFamily
from omnicaptcha.metrics import Metrics
from omnicaptcha.models import Recognizer, default_model

BEST_CHECKPOINT = "best.safetensors"
HISTORY_FILE = "history.jsonl"
MIN_STEPS = 4


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters of a training run.

    Attributes:
        architecture: Name of a registered architecture.
        epochs: Passes over the training set.
        batch_size: Images per optimization step.
        learning_rate: Peak learning rate of the one-cycle schedule.
        weight_decay: Decoupled weight decay, applied to weights only.
        warmup_fraction: Share of the steps spent ramping the rate up.
        grad_clip: Maximum gradient norm.
        augment: Whether to distort training images.
        seed: Seed for initialization, shuffling and augmentation.

    """

    architecture: str = "ctc-transformer"
    epochs: int = 20
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    grad_clip: float = 1.0
    augment: bool = True
    seed: int = 0


def build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.AdamW:
    """AdamW with weight decay on weight matrices only, not biases or norms."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )


def train(
    family: CaptchaFamily,
    train_set: CaptchaDataset,
    val_set: CaptchaDataset,
    config: TrainConfig,
    out_dir: Path,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> tuple[Recognizer, Metrics]:
    """Train a recognizer and keep the checkpoint with the best validation score.

    Writes ``best.safetensors`` and ``history.jsonl`` (one line per epoch) to
    ``out_dir``.

    Returns:
        The model at its last epoch and the best validation metrics.

    Raises:
        ValueError: if the run is too short for the learning-rate schedule.

    """
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)

    model = default_model(config.architecture, family).to(device)
    optimizer = build_optimizer(model, config)
    total_steps = config.epochs * train_set.num_batches(config.batch_size)
    if total_steps < MIN_STEPS:
        raise ValueError(
            f"The run has {total_steps} optimization steps; the one-cycle schedule needs "
            f"at least {MIN_STEPS}. Use more epochs, more images or a smaller batch."
        )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        total_steps=total_steps,
        # The schedule needs at least two warm-up steps, which matters only in tiny runs.
        pct_start=min(0.5, max(config.warmup_fraction, 2 / total_steps)),
    )
    augmentation = Augmentation() if config.augment else None
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / HISTORY_FILE
    history_path.write_text("")
    best: Metrics | None = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        started = time.perf_counter()
        running_loss, steps = 0.0, 0

        for batch in train_set.batches(config.batch_size, device, shuffle=generator):
            images = batch.images if augmentation is None else augmentation(batch.images, generator)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            loss = model.loss(logits, batch.targets, batch.lengths)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            steps += 1

        metrics = evaluate(model, val_set, device)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / steps,
            "seconds": round(time.perf_counter() - started, 1),
            **{f"val_{name}": value for name, value in metrics.to_dict().items()},
        }
        with history_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        log(
            f"epoch {epoch:>3}/{config.epochs}  loss {record['train_loss']:.4f}  "
            f"val exact {metrics.exact_match:.4f}  "
            f"ignoring case {metrics.exact_match_ignoring_case:.4f}  "
            f"CER {metrics.character_error_rate:.4f}  ({record['seconds']}s)"
        )

        if best is None or metrics.exact_match > best.exact_match:
            best = metrics
            save_checkpoint(
                out_dir / BEST_CHECKPOINT,
                model,
                family,
                extra={
                    "train": asdict(config),
                    "epoch": epoch,
                    "train_images": len(train_set),
                    "validation": metrics.to_dict(),
                },
            )

    assert best is not None
    return model, best
