import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: Path) -> dict:
    """Load a YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Set the random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def get_device(name: str = "auto") -> torch.device:
    """Get the appropriate device (GPU if available, else CPU)."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available on this machine.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available on this machine.")
    return torch.device(name)
