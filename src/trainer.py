"""
Training and evaluation engine.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional
import time


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss, total_acc = 0.0, 0.0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_acc += accuracy(logits, y_batch)

    n = len(loader)
    return {"loss": total_loss / n, "acc": total_acc / n}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss, total_acc = 0.0, 0.0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        total_loss += criterion(logits, y_batch).item()
        total_acc += accuracy(logits, y_batch)

    n = len(loader)
    return {"loss": total_loss / n, "acc": total_acc / n}


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    lr: float = 0.01,
    optimizer_name: str = "adam",
    device: Optional[torch.device] = None,
    verbose: bool = True,
    log_every: int = 10,
) -> Dict[str, List[float]]:
    """
    Full training loop with validation.

    Returns a history dict with keys:
        train_loss, train_acc, val_loss, val_acc
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    optimizers = {
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD,
        "rmsprop": torch.optim.RMSprop,
    }
    if optimizer_name not in optimizers:
        raise ValueError(f"Unknown optimizer '{optimizer_name}'. Choose from: {list(optimizers)}")

    optimizer = optimizers[optimizer_name](model.parameters(), lr=lr)

    history: Dict[str, List[float]] = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
    }

    if verbose:
        print(f"Training on {device} for {epochs} epochs")
        print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>10}  {'Val Loss':>8}  {'Val Acc':>8}")
        print("-" * 52)

    for epoch in range(1, epochs + 1):
        t_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_metrics = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(t_metrics["loss"])
        history["train_acc"].append(t_metrics["acc"])
        history["val_loss"].append(v_metrics["loss"])
        history["val_acc"].append(v_metrics["acc"])

        if verbose and (epoch % log_every == 0 or epoch == 1):
            print(
                f"{epoch:>6}  "
                f"{t_metrics['loss']:>10.4f}  "
                f"{t_metrics['acc']:>9.1%}  "
                f"{v_metrics['loss']:>8.4f}  "
                f"{v_metrics['acc']:>7.1%}"
            )

    if verbose:
        best_val = max(history["val_acc"])
        print(f"\nBest val accuracy: {best_val:.1%}")

    return history
