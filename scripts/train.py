import argparse
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import yaml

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
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    if args.epochs is not None:
        config["training"]["num_epochs"] = args.epochs

    if args.device is not None:
        config["device"] = args.device

    epochs = config["training"]["num_epochs"]

    if epochs <= 0:
        raise ValueError("Number of epochs must be a positive integer.")

    if config["model"]["name"] != "resnet18_cifar":
        raise ValueError("Currently, only 'resnet18_cifar' is supported as the model name.")

    if config["model"].get("pretrained", False):
        raise ValueError("Pretrained models are not supported for this project.")

    set_seed(config["seed"])
    device = get_device(config["device"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"{config['experiment_name']}_{timestamp}"
    run_dir = Path(config["output"]["root"]) / run_name

    checkpoint_dir = run_dir / "checkpoints"
    metrics_dir = run_dir / "metrics"

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir()
    metrics_dir.mkdir()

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
        environment_info["gpu"] = torch.version.get_device_name(0)

    with (run_dir / "environment.json").open("w", encoding="utf-8") as f:
        json.dump(environment_info, f, indent=2, ensure_ascii=False)

    train_loader, validation_loader, _ = build_loaders(config, device)

    split_indices = {
        "train": [
            int(idx) for idx in train_loader.dataset.indices
        ],
        "validation": [
            int(idx) for idx in validation_loader.dataset.indices
        ],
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

    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Output directory: {run_dir}")
    print(f"Test dataset is not used in training.")

    with metrics_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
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
                path=checkpoint_dir / f"last.pt",
                **checkpoint_arguments,
            )

            if is_best:
                save_checkpoint(
                    path=checkpoint_dir / f"best.pt",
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
                print(f"New best validation accuracy: {100 * best_validation_accuracy:.2f}% at epoch {epoch}")

    summary = {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "completed_epochs": epochs,
    }

    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Training completed. Best validation accuracy: {100 * best_validation_accuracy:.2f}% at epoch {best_epoch}.")
    print(f"Results and checkpoints are saved in: {run_dir}")

if __name__ == "__main__":
    main()