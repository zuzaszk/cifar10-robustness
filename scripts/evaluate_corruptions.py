import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from src.data import get_transforms
from src.models import build_model
from src.utils import get_device


class CIFAR10CorruptionDataset(Dataset):
    """One corruption type at one severity level."""

    def __init__(
        self, root: str, corruption: str, severity: int, transform: transforms.Compose
    ) -> None:
        root = Path(root)

        if severity not in range(1, 6):
            raise ValueError("Severity must be between 1 and 5.")

        image_path = root / f"{corruption}.npy"
        label_path = root / "labels.npy"

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        # Memory mapping avoids loading all images into RAM.
        all_images = np.load(image_path, mmap_mode="r")
        all_labels = np.load(label_path, mmap_mode="r")

        if all_images.shape != (50000, 32, 32, 3):
            raise ValueError(f"Unexpected image shape: {all_images.shape}")

        start = (severity - 1) * 10000
        end = severity * 10000

        self.images = all_images[start:end]

        # Handle labels stored once or repeated for all severities.
        if all_labels.shape == (10000,):
            self.labels = all_labels
        elif all_labels.shape == (50000,):
            self.labels = all_labels[start:end]
        else:
            raise ValueError(f"Unexpected label shape: {all_labels.shape}")

        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = np.array(self.images[index], copy=True)
        label = int(self.labels[index])

        return self.transform(image), label


@torch.inference_mode()
def evaluate_accuracy(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> float:
    model.eval()

    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Evaluation", leave=False):
        images = images.to(
            device,
            non_blocking=device.type == "cuda",
        )
        labels = labels.to(
            device,
            non_blocking=device.type == "cuda",
        )

        predictions = model(images).argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate robustness on selected CIFAR-10-C corruptions."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=["gaussian_noise", "defocus_blur", "brightness"],
    )
    parser.add_argument(
        "--severities",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
    )
    args = parser.parse_args()

    if any(severity not in range(1, 6) for severity in args.severities):
        raise ValueError("All severities must be between 1 and 5.")

    checkpoint_path = Path(args.checkpoint).resolve()
    run_dir = checkpoint_path.parent.parent

    # Read the clean-test result for the same checkpoint.
    clean_results_path = run_dir / "metrics" / "test_results.json"

    with clean_results_path.open("r", encoding="utf-8") as file:
        clean_results = json.load(file)

    device = get_device(args.device)

    # Load only a trusted checkpoint from this project.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if (
        clean_results["checkpoint_file"] != checkpoint_path.name
        or clean_results["checkpoint_epoch"] != checkpoint["epoch"]
    ):
        raise ValueError("Clean-test results do not match the selected checkpoint.")

    clean_accuracy = float(clean_results["test_accuracy"])

    model = build_model(num_classes=checkpoint["config"]["model"]["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Convert NumPy images to PIL, then reuse clean evaluation preprocessing.
    _, eval_transform = get_transforms()

    corruption_transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            eval_transform,
        ]
    )

    output_path = run_dir / "metrics" / "corruption_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "corruption",
        "severity",
        "accuracy",
        "clean_accuracy",
        "drop_pp",
    ]

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Clean test accuracy: {100 * clean_accuracy:.2f}%")

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for corruption in args.corruptions:
            for severity in args.severities:
                print(f"\n{corruption} | severity {severity}")

                dataset = CIFAR10CorruptionDataset(
                    root=args.data_dir,
                    corruption=corruption,
                    severity=severity,
                    transform=corruption_transform,
                )

                loader = DataLoader(
                    dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=device.type == "cuda",
                )

                accuracy = evaluate_accuracy(model, loader, device)
                drop_pp = 100 * (clean_accuracy - accuracy)

                writer.writerow(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "accuracy": accuracy,
                        "clean_accuracy": clean_accuracy,
                        "drop_pp": drop_pp,
                    }
                )
                file.flush()

                print(f"Accuracy: {100 * accuracy:.2f}%")
                print(f"Drop: {drop_pp:.2f} percentage points")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
