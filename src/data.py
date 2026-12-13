import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Normalization parameters for CIFAR-10
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Get the data transformations for training and evaluation."""
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return train_transform, eval_transform


def make_split_indices(
    targets: list, validation_size: int, seed: int
) -> tuple[list[int], list[int]]:
    """Split with the same number of samples per class in the validation set."""
    targets = np.asarray(targets)
    classes = np.unique(targets)
    num_classes = len(classes)

    if not 0 < validation_size < len(targets):
        raise ValueError(
            "Validation size must be between 0 and the total number of samples."
        )

    if validation_size % num_classes != 0:
        raise ValueError("Validation size must be divisible by the number of classes.")

    rng = np.random.default_rng(seed)
    validation_per_class = validation_size // num_classes

    train_indices = []
    validation_indices = []

    for class_id in classes:
        indices = np.flatnonzero(targets == class_id)
        rng.shuffle(indices)

        if validation_per_class > len(indices):
            raise ValueError(
                f"Not enough samples for class {class_id} to create a validation set of size {validation_per_class}."
            )

        validation_indices.extend(indices[:validation_per_class])
        train_indices.extend(indices[validation_per_class:])

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)

    return train_indices, validation_indices


def build_datasets(
    root: str, validation_size: int = 5000, seed: int = 42
) -> tuple[Subset, Subset, Subset]:
    """Build the training and validation datasets."""
    train_transform, eval_transform = get_transforms()
    train_source = datasets.CIFAR10(
        root=root, train=True, download=True, transform=train_transform
    )
    validation_source = datasets.CIFAR10(
        root=root, train=True, download=True, transform=eval_transform
    )

    train_indices, validation_indices = make_split_indices(
        targets=train_source.targets, validation_size=validation_size, seed=seed
    )

    train_subset = Subset(train_source, train_indices)
    val_subset = Subset(validation_source, validation_indices)
    test_dataset = datasets.CIFAR10(
        root=root, train=False, download=True, transform=eval_transform
    )
    return train_subset, val_subset, test_dataset


def build_loaders(
    config: dict, device: torch.device
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Prepare the data loaders incrementally for training, validation, and testing."""
    data_config = config["data"]
    train_dataset, validation_dataset, test_dataset = build_datasets(
        root=data_config["root"],
        validation_size=data_config["validation_size"],
        seed=config["seed"],
    )

    generator = torch.Generator()
    generator.manual_seed(config["seed"])

    common_options = {
        "batch_size": data_config["batch_size"],
        "num_workers": data_config["num_workers"],
        "pin_memory": device.type == "cuda",
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_options,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common_options,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_options,
    )

    return train_loader, validation_loader, test_loader
