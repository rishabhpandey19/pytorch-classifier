"""
Model checkpoint saving and loading.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional
import json


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: Dict[str, list],
    config: Dict[str, Any],
    path: str = "checkpoints/best_model.pt",
) -> None:
    """Save model weights, optimizer state, history, and config."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "config": config,
        },
        path,
    )
    print(f"Checkpoint saved → {path}")


def load_checkpoint(
    model: nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Load a checkpoint into model (and optionally optimizer).

    Returns the full checkpoint dict (epoch, history, config).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    print(f"Loaded checkpoint from epoch {ckpt['epoch']} — {path}")
    return ckpt
