"""Command-line interface."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from omnicaptcha.checkpoint import load_checkpoint, read_metadata
from omnicaptcha.data import CaptchaDataset
from omnicaptcha.device import resolve_device
from omnicaptcha.evaluate import evaluate
from omnicaptcha.families import FAMILIES, get_family
from omnicaptcha.models import ARCHITECTURES
from omnicaptcha.negatives import write_negatives
from omnicaptcha.router import Router, RouterDataset, train_router
from omnicaptcha.solver import CaptchaSolver
from omnicaptcha.train import TrainConfig, train

NOVELTIES_FILE = "novelties.csv"


def class_dirs(root: Path) -> dict[str, Path]:
    """Map each immediate subdirectory of ``root`` to a class of that name."""
    directories = {child.name: child for child in sorted(root.iterdir()) if child.is_dir()}
    if not directories:
        raise FileNotFoundError(f"{root} has no class subdirectories.")
    return directories


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="omnicaptcha",
        description="Train and evaluate recognizers on locally generated CAPTCHA datasets.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def add_device(command: argparse.ArgumentParser) -> None:
        command.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")

    solve = commands.add_parser("solve", help="read image files with a trained model")
    solve.add_argument("weights", type=Path)
    solve.add_argument("images", type=Path, nargs="+")
    add_device(solve)

    training = commands.add_parser("train", help="train a recognizer")
    defaults = TrainConfig()
    training.add_argument("--family", choices=sorted(FAMILIES), required=True)
    training.add_argument(
        "--architecture", choices=sorted(ARCHITECTURES), default=defaults.architecture
    )
    training.add_argument("--train", type=Path, required=True, help="training dataset directory")
    training.add_argument("--val", type=Path, required=True, help="validation dataset directory")
    training.add_argument("--out", type=Path, required=True, help="directory for the run")
    training.add_argument("--epochs", type=int, default=defaults.epochs)
    training.add_argument("--batch-size", type=int, default=defaults.batch_size)
    training.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    training.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    training.add_argument("--seed", type=int, default=defaults.seed)
    training.add_argument("--no-augment", action="store_true")
    training.add_argument("--limit", type=int, help="use only the first N training images")
    add_device(training)

    evaluation = commands.add_parser("evaluate", help="score a model on a labelled dataset")
    evaluation.add_argument("weights", type=Path)
    evaluation.add_argument("dataset", type=Path)
    add_device(evaluation)

    info = commands.add_parser("info", help="show what a checkpoint contains")
    info.add_argument("weights", type=Path)

    negatives = commands.add_parser(
        "negatives", help="write synthetic 'other' images for the router"
    )
    negatives.add_argument("out", type=Path, help="output directory")
    negatives.add_argument("count", type=int, help="how many images to write")
    negatives.add_argument("--seed", type=int, default=0)

    router = commands.add_parser("train-router", help="train the family router")
    router.add_argument(
        "--train", type=Path, required=True, help="directory with one subdirectory per class"
    )
    router.add_argument(
        "--val", type=Path, required=True, help="directory with one subdirectory per class"
    )
    router.add_argument("--out", type=Path, required=True, help="directory for the run")
    router.add_argument("--epochs", type=int, default=15)
    router.add_argument("--batch-size", type=int, default=128)
    router.add_argument("--learning-rate", type=float, default=1e-3)
    router.add_argument(
        "--threshold", type=float, default=0.5, help="confidence to accept a family"
    )
    router.add_argument("--seed", type=int, default=0)
    router.add_argument("--limit", type=int, help="use only the first N images of each class")
    add_device(router)

    detect = commands.add_parser("detect", help="identify the family of image files")
    detect.add_argument("router", type=Path, help="a router checkpoint")
    detect.add_argument("images", type=Path, nargs="+")
    detect.add_argument("--collect", type=Path, help="copy unknown images here for later study")
    add_device(detect)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return the exit status."""
    args = build_parser().parse_args(argv)

    if args.command == "solve":
        solver = CaptchaSolver.from_checkpoint(args.weights, args.device)
        for path, prediction in zip(args.images, solver.solve_batch(args.images), strict=True):
            print(f"{path}\t{prediction.text}\t{prediction.confidence:.3f}")

    elif args.command == "train":
        family = get_family(args.family)
        device = resolve_device(args.device)
        config = TrainConfig(
            architecture=args.architecture,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            augment=not args.no_augment,
            seed=args.seed,
        )
        print(f"Loading datasets on {device}...", file=sys.stderr)
        train_set = CaptchaDataset(args.train, family, limit=args.limit)
        val_set = CaptchaDataset(args.val, family)
        print(f"{len(train_set)} training and {len(val_set)} validation images", file=sys.stderr)
        _, best = train(
            family,
            train_set,
            val_set,
            config,
            args.out,
            device,
            log=lambda line: print(line, file=sys.stderr, flush=True),
        )
        print(json.dumps(best.to_dict(), indent=2))

    elif args.command == "evaluate":
        device = resolve_device(args.device)
        model, family = load_checkpoint(args.weights, device)
        metrics = evaluate(model, CaptchaDataset(args.dataset, family), device)
        print(json.dumps(metrics.to_dict(), indent=2))

    elif args.command == "info":
        print(json.dumps(read_metadata(args.weights), indent=2))

    elif args.command == "negatives":
        paths = write_negatives(args.out, args.count, args.seed)
        print(f"Wrote {len(paths)} negative images to {args.out}", file=sys.stderr)

    elif args.command == "train-router":
        device = resolve_device(args.device)
        print(f"Loading datasets on {device}...", file=sys.stderr)
        router_train = RouterDataset(class_dirs(args.train), limit_per_class=args.limit)
        router_val = RouterDataset(class_dirs(args.val))
        print(
            f"{len(router_train)} training and {len(router_val)} validation images "
            f"over classes: {', '.join(router_train.class_names)}",
            file=sys.stderr,
        )
        _, router_best = train_router(
            router_train,
            router_val,
            args.out,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            threshold=args.threshold,
            seed=args.seed,
            log=lambda line: print(line, file=sys.stderr, flush=True),
        )
        print(json.dumps(router_best.to_dict(), indent=2))

    elif args.command == "detect":
        router = Router.from_checkpoint(args.router, args.device)
        detections = router.detect_batch(args.images)
        collected = 0
        for path, detection in zip(args.images, detections, strict=True):
            name = detection.family if detection.known else "unknown"
            print(f"{path}\t{name}\t{detection.confidence:.3f}")
            if args.collect is not None and not detection.known:
                collected += _collect(args.collect, path, detection.label, detection.confidence)
        if args.collect is not None:
            print(f"Collected {collected} unknown images in {args.collect}", file=sys.stderr)

    return 0


def _collect(directory: Path, image: Path, label: str, confidence: float) -> int:
    """Copy one unknown image into the novelty directory and log it. Returns 1."""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / image.name
    shutil.copy2(image, destination)
    manifest = directory / NOVELTIES_FILE
    new_file = not manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["filename", "closest_class", "confidence"])
        writer.writerow([image.name, label, f"{confidence:.4f}"])
    return 1


if __name__ == "__main__":
    sys.exit(main())
