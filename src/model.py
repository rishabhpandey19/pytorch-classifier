"""
Neural network model definitions for binary/multi-class classification.
"""

import torch
import torch.nn as nn
from typing import List, Optional


class Classifier(nn.Module):
    """
    Flexible feedforward neural network for classification.

    Args:
        input_dim:   Number of input features.
        hidden_dims: List of hidden layer sizes.
        output_dim:  Number of output classes.
        activation:  Activation function name ('relu', 'tanh', 'sigmoid', 'leaky_relu').
        dropout:     Dropout probability (0 = disabled).
    """

    ACTIVATIONS = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
    }

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        super().__init__()

        if activation not in self.ACTIVATIONS:
            raise ValueError(
                f"Unknown activation '{activation}'. "
                f"Choose from: {list(self.ACTIVATIONS)}"
            )

        act_fn = self.ACTIVATIONS[activation]
        layers: List[nn.Module] = []
        in_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(act_fn())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return predicted class indices."""
        with torch.no_grad():
            logits = self.forward(x)
            return logits.argmax(dim=1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities via softmax."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)
