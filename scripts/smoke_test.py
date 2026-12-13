import argparse

import torch
from torch import nn

from src.data import build_loaders
from src.models import build_model
from src.utils import get_device, load_config, set_seed


def main():

    parser = argparse.ArgumentParser(
        description="Smoke test for CIFAR-10 model training."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/resnet18.yaml",
        help="Path to the configuration file.",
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

    # Set random seed for reproducibility
    set_seed(config["seed"])

    # Get device (GPU if available, else CPU)
    device = get_device(args.device or config["device"])
    config["data"]["batch_size"] = 16

    # Build data loaders
    train_loader, validation_loader, test_loader = build_loaders(config, device)

    print(f"Using device: {device}")
    print(f"Number of training batches: {len(train_loader)}")
    print(f"Number of validation batches: {len(validation_loader)}")
    print(f"Number of test batches: {len(test_loader)}")

    # Check if train and validation are not overlapping
    train_indices = set(train_loader.dataset.indices)
    validation_indices = set(validation_loader.dataset.indices)
    assert train_indices.isdisjoint(validation_indices), (
        "Train and validation datasets overlap!"
    )

    # Build model
    model = build_model(num_classes=config["model"]["num_classes"]).to(device)

    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Model has {parameter_count} trainable parameters.")

    # Get a single batch of data to verify the data loader
    images, labels = next(iter(train_loader))
    images, labels = images.to(device), labels.to(device)

    print(f"Input batch shape: {images.shape}")
    print(f"Input batch labels shape: {labels.shape}")

    assert images.shape == (16, 3, 32, 32), "Input batch shape is incorrect."
    assert labels.shape == (16,), "Input batch labels shape is incorrect."

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # Perform a single training step as a smoke test
    model.train()

    # Keep a copy of the model's weights before training to verify that they change after the training step
    weights_before = model.fc.weight.detach().clone()

    optimizer.zero_grad()

    logits = model(images)
    loss = criterion(logits, labels)

    assert logits.shape == (16, 10), "Logits shape is incorrect."
    assert torch.isfinite(loss).item(), "Loss is not finite."

    loss.backward()
    optimizer.step()

    weights_changed = not torch.equal(weights_before, model.fc.weight.detach())
    assert weights_changed, "Model weights did not change after the training step."

    print("Output logits shape:", logits.shape)
    print("Loss value:", loss.item())
    print("Model weights changed after the training step:", weights_changed)

    print("[OK] Smoke test completed successfully.")


if __name__ == "__main__":
    main()
