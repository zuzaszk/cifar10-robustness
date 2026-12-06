import torch
from tqdm.auto import tqdm

def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Train the model for one epoch."""
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(loader, desc="Training", leave=False)

    for images, labels in progress_bar:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss encountered: {loss.item()}")
        
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        predictions = logits.detach().argmax(dim=1)

        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

        progress_bar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            accuracy=f"{100 * total_correct / total_samples:.2f}%"
        )

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }

@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate the model on a validation or test set."""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(loader, desc="Validating", leave=False)

    for images, labels in progress_bar:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss encountered: {loss.item()}")

        batch_size = labels.size(0)
        predictions = logits.argmax(dim=1)

        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

        progress_bar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            accuracy=f"{100 * total_correct / total_samples:.2f}%"
        )

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }