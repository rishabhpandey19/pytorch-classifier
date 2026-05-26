"""
Visualization utilities for training metrics and decision boundaries.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn as nn
from typing import Dict, List, Optional


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> None:
    """Plot loss and accuracy curves side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train", color="#7F77DD", linewidth=2)
    ax1.plot(epochs, history["val_loss"], label="Val", color="#AFA9EC", linewidth=2, linestyle="--")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train", color="#1D9E75", linewidth=2)
    ax2.plot(epochs, history["val_acc"], label="Val", color="#5DCAA5", linewidth=2, linestyle="--")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Training Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_decision_boundary(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: Optional[torch.device] = None,
    resolution: float = 0.02,
    save_path: Optional[str] = None,
    title: str = "Decision Boundary",
) -> None:
    """Visualize a 2D decision boundary for binary or multi-class problems."""
    if X.shape[1] != 2:
        raise ValueError("Decision boundary plot requires exactly 2 input features.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model = model.to(device)

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, resolution),
        np.arange(y_min, y_max, resolution),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_tensor = torch.tensor(grid, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(grid_tensor)
        Z = logits.argmax(dim=1).cpu().numpy()

    Z = Z.reshape(xx.shape)

    colors = ["#1D9E75", "#7F77DD", "#D85A30", "#BA7517"]
    n_classes = len(np.unique(y))
    cmap_bg = plt.cm.colors.ListedColormap([c + "55" for c in colors[:n_classes]])
    cmap_pts = plt.cm.colors.ListedColormap(colors[:n_classes])

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_bg)
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_pts, edgecolors="white", linewidth=0.5, s=30)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

    patches = [mpatches.Patch(color=colors[i], label=f"Class {i}") for i in range(n_classes)]
    ax.legend(handles=patches, loc="upper right")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()
