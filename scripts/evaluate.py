import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from tqdm.auto import tqdm

from src.data import get_transforms
from src.models import build_model
from src.utils import get_device


@torch.inference_mode()
def evaluate_test(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> dict:
    """Evaluate a fixed model on the CIFAR-10 test set."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in tqdm(loader, desc="Test"):
        images = images.to(
            device,
            non_blocking=device.type == "cuda",
        )
        labels = labels.to(
            device,
            non_blocking=device.type == "cuda",
        )

        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

    return {
        "test_loss": total_loss / total_samples,
        "test_accuracy": total_correct / total_samples,
        "correct_predictions": total_correct,
        "total_samples": total_samples,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on the CIFAR-10 test set."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    device = get_device(args.device)

    # Load only trusted checkpoints created by this project.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint["config"]

    model = build_model(
        num_classes=config["model"]["num_classes"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Use exactly the same evaluation preprocessing as validation.
    _, eval_transform = get_transforms()

    test_dataset = CIFAR10(
        root=args.data_root,
        train=False,
        download=True,
        transform=eval_transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Test images: {len(test_dataset)}")

    results = evaluate_test(model, test_loader, device)

    results.update(
        {
            "checkpoint_file": checkpoint_path.name,
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "validation_accuracy_at_selection": float(
                checkpoint["best_validation_accuracy"]
            ),
            "device": str(device),
        }
    )

    # Expected structure: experiment/checkpoints/best.pt
    run_dir = checkpoint_path.parent.parent
    output_path = run_dir / "metrics" / "test_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"\nTest loss: {results['test_loss']:.4f}")
    print(f"Test accuracy: {100 * results['test_accuracy']:.2f}%")
    print(
        f"Correct predictions: "
        f"{results['correct_predictions']}/{results['total_samples']}"
    )
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
