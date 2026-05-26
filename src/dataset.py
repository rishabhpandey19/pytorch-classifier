"""
Dataset loading and preprocessing utilities.
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.datasets import (
    make_circles,
    make_moons,
    make_blobs,
    make_classification,
)
from sklearn.preprocessing import StandardScaler
import numpy as np
from typing import Tuple, Optional


DATASETS = {
    "circles": lambda n, noise: make_circles(n_samples=n, noise=noise, random_state=42),
    "moons": lambda n, noise: make_moons(n_samples=n, noise=noise, random_state=42),
    "blobs": lambda n, noise: make_blobs(n_samples=n, centers=2, random_state=42),
    "linear": lambda n, noise: make_classification(
        n_samples=n, n_features=2, n_redundant=0,
        n_informative=2, random_state=42
    ),
}


class ClassificationDataset(Dataset):
    """Wraps numpy arrays into a PyTorch Dataset."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def load_dataset(
    name: str = "circles",
    n_samples: int = 400,
    noise: float = 0.15,
    val_split: float = 0.2,
    batch_size: int = 32,
    scale: bool = True,
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Load a synthetic classification dataset and return DataLoaders.

    Args:
        name:       Dataset name — one of 'circles', 'moons', 'blobs', 'linear'.
        n_samples:  Total number of samples.
        noise:      Noise level applied to the dataset.
        val_split:  Fraction of data used for validation.
        batch_size: Mini-batch size.
        scale:      Whether to apply StandardScaler.

    Returns:
        (train_loader, val_loader, input_dim)
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(DATASETS)}")

    X, y = DATASETS[name](n_samples, noise)

    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    dataset = ClassificationDataset(X, y)
    n_val = int(len(dataset) * val_split)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    return train_loader, val_loader, X.shape[1]
