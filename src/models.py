from torch import nn
from torchvision.models import resnet18


def build_model(num_classes: int = 10) -> nn.Module:
    """Build a ResNet-18 model for CIFAR-10 classification."""
    model = resnet18(weights=None)  # Initialize without pre-trained weights

    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )

    model.maxpool = (
        nn.Identity()
    )  # Remove the max pooling layer to preserve spatial dimensions

    model.fc = nn.Linear(
        in_features=model.fc.in_features,
        out_features=num_classes,
    )

    return model
