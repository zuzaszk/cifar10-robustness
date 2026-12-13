import torch
import torch.nn as nn

from src.models import build_model


def test_model_has_cifar_architecture():
    """The architecture is adapted for small CIFAR-10 images."""
    model = build_model(num_classes=10)

    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert model.conv1.padding == (1, 1)

    assert isinstance(model.maxpool, nn.Identity)
    assert model.fc.out_features == 10


def test_model_output_shape_and_values():
    """Each image produces ten finite logits."""
    model = build_model(num_classes=10)
    model.eval()

    images = torch.randn(2, 3, 32, 32)

    with torch.inference_mode():
        logits = model(images)

    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all().item()
