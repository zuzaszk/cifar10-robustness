from pathlib import Path

import torch


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    best_validation_accuracy: float,
    config: dict,
) -> None:
    """Save the model checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_validation_accuracy": best_validation_accuracy,
        "config": config,
    }
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)

    temporary_path.replace(
        path
    )  # Atomically replace the old checkpoint with the new one
