from __future__ import annotations

from torch import nn


class MLPClassifier(nn.Module):
    """A compact multilayer perceptron for binary classification."""

    def __init__(self, input_dim: int = 2, hidden_dim: int = 16, output_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)
