import argparse
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import torch
import torchvision
import yaml
from torch import nn

from src.checkpoints import save_checkpoint
from src.data import build_loaders
from src.engine import evaluate, train_one_epoch
from src.models import build_model
from src.utils import get_device, load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description="Train a model on CIFAR-10.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/resnet18.yaml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the number of epochs specified in the configuration file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use for training (e.g., 'cpu', 'cuda', 'mps', or 'auto').",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Override the output directory specified in the configuration file.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume training from the latest checkpoint.",
    )
    args = parser.parse_args()

    resume_checkpoint = None

    if args.resume is not None:
        if args.epochs is not None:
            raise ValueError(
                "Cannot specify both --resume and --epochs. Do not override epochs when resuming from a checkpoint."
            )

        if args.output_root is not None:
            raise ValueError(
                "Cannot specify both --resume and --output-root. Do not override output directory when resuming from a checkpoint."
            )

        resume_checkpoint = torch.load(
            args.resume, map_location="cpu", weights_only=True
        )
        config = resume_checkpoint["config"]
    else:
        config = load_config(Path(args.config))
        if args.epochs is not None:
            config["training"]["epochs"] = args.epochs
        if args.output_root is not None:
            config["output"]["root"] = args.output_root

    if args.device is not None:
        config["device"] = args.device

    epochs = config["training"]["epochs"]

    if epochs <= 0:
        raise ValueError("Number of epochs must be a positive integer.")

    if config["model"]["name"] != "resnet18_cifar":
        raise ValueError(
            "Currently, only 'resnet18_cifar' is supported as the model name."
        )

    if config["model"].get("pretrained", False):
        raise ValueError("Pretrained models are not supported for this project.")

    set_seed(config["seed"])
    device = get_device(config["device"])

    if args.resume is not None:
        checkpoint_path = Path(args.resume).resolve()
        run_dir = checkpoint_path.parent.parent
        if not (run_dir / "metrics" / "training.csv").exists():
            raise FileNotFoundError(
                f"Metrics file not found in the checkpoint directory: {run_dir / 'metrics' / 'training.csv'}"
            )
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_name = f"{config['experiment_name']}_{timestamp}"
        run_dir = Path(config["output"]["root"]) / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = run_dir / "checkpoints"
    metrics_dir = run_dir / "metrics"

    checkpoint_dir.mkdir(exist_ok=True)
    metrics_dir.mkdir(exist_ok=True)

    with (run_dir / "config.yaml").open("w") as f:
        yaml.dump(config, f, sort_keys=False, allow_unicode=True)

    environment_info = {
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "device": str(device),
        "platform": platform.platform(),
    }

    if device.type == "cuda":
        environment_info["gpu"] = torch.cuda.get_device_name(0)

    with (run_dir / "environment.json").open("w", encoding="utf-8") as f:
        json.dump(environment_info, f, indent=2, ensure_ascii=False)

    train_loader, validation_loader, _ = build_loaders(config, device)

    split_indices = {
        "train": [int(idx) for idx in train_loader.dataset.indices],
        "validation": [int(idx) for idx in validation_loader.dataset.indices],
    }

    with (run_dir / "split_indices.json").open("w", encoding="utf-8") as f:
        json.dump(split_indices, f, indent=2, ensure_ascii=False)

    model = build_model(num_classes=config["model"]["num_classes"]).to(device)

    criterion = nn.CrossEntropyLoss()

    training_config = config["training"]

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=training_config["learning_rate"],
        momentum=training_config["momentum"],
        weight_decay=training_config["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    metrics_path = metrics_dir / "training.csv"

    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "validation_loss",
        "validation_accuracy",
        "learning_rate",
        "epoch_seconds",
    ]

    best_validation_accuracy = -1.0
    best_epoch = 0
    start_epoch = 1

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        best_validation_accuracy = resume_checkpoint.get(
            "best_validation_accuracy", -1.0
        )
        completed_epochs = resume_checkpoint.get("epoch", 0)
        start_epoch = completed_epochs + 1

        with metrics_path.open("r", newline="", encoding="utf-8") as csvfile:
            previous_rows = [
                row
                for row in csv.DictReader(csvfile)
                if int(row["epoch"]) <= completed_epochs
            ]
        if previous_rows:
            best_row = max(
                previous_rows, key=lambda row: float(row["validation_accuracy"])
            )
            best_epoch = int(best_row["epoch"])

        with metrics_path.open("w", newline="", encoding="utf-8") as csvfile:
            previous_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            previous_writer.writeheader()
            previous_writer.writerows(previous_rows)

        if start_epoch > epochs:
            print(
                f"Training already completed up to epoch {completed_epochs}. No further training will be performed."
            )
            return

        print(
            f"Resuming training from checkpoint: {start_epoch}/{epochs} | Best validation accuracy so far: {100 * best_validation_accuracy:.2f}% at epoch {best_epoch}"
        )

    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Output directory: {run_dir}")
    print("Test dataset is not used in training.")

    with metrics_path.open(
        "a" if resume_checkpoint is not None else "w", newline="", encoding="utf-8"
    ) as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if resume_checkpoint is None:
            writer.writeheader()

        for epoch in range(start_epoch, epochs + 1):
            start_time = time.perf_counter()

            learning_rate = optimizer.param_groups[0]["lr"]

            print(f"Epoch {epoch}/{epochs} | Learning Rate: {learning_rate:.6f}")

            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
            )

            validation_metrics = evaluate(
                model=model,
                loader=validation_loader,
                criterion=criterion,
                device=device,
            )

            epoch_seconds = time.perf_counter() - start_time

            scheduler.step()

            metrics_row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "validation_loss": validation_metrics["loss"],
                "validation_accuracy": validation_metrics["accuracy"],
                "learning_rate": learning_rate,
                "epoch_seconds": epoch_seconds,
            }

            writer.writerow(metrics_row)
            csvfile.flush()

            is_best = validation_metrics["accuracy"] > best_validation_accuracy
            if is_best:
                best_validation_accuracy = validation_metrics["accuracy"]
                best_epoch = epoch

            checkpoint_arguments = {
                "model": model,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "epoch": epoch,
                "best_validation_accuracy": best_validation_accuracy,
                "config": config,
            }

            save_checkpoint(
                path=checkpoint_dir / "last.pt",
                **checkpoint_arguments,
            )

            if is_best:
                save_checkpoint(
                    path=checkpoint_dir / "best.pt",
                    **checkpoint_arguments,
                )

            print(
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f}, "
                f"Train Acc: {100 * train_metrics['accuracy']:.2f}% | "
                f"Val Loss: {validation_metrics['loss']:.4f}, "
                f"Val Acc: {100 * validation_metrics['accuracy']:.2f}% | "
                f"LR: {learning_rate:.6f} | "
                f"Time: {epoch_seconds:.2f}s"
            )

            if is_best:
                print(
                    f"New best validation accuracy: {100 * best_validation_accuracy:.2f}% at epoch {epoch}"
                )

    summary = {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "completed_epochs": epochs - start_epoch + 1,
    }

    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"Training completed. Best validation accuracy: {100 * best_validation_accuracy:.2f}% at epoch {best_epoch}."
    )
    print(f"Results and checkpoints are saved in: {run_dir}")


if __name__ == "__main__":
    main()
