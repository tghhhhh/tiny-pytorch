from __future__ import annotations

import torch
from torch.utils.data import TensorDataset, random_split


def make_blobs(
    samples: int = 1_000,
    features: int = 2,
    seed: int = 42,
) -> TensorDataset:
    """Create a simple binary classification dataset."""
    if samples < 2:
        raise ValueError("samples must be at least 2")
    if features < 2:
        raise ValueError("features must be at least 2")

    generator = torch.Generator().manual_seed(seed)
    half = samples // 2
    remainder = samples - half

    class_zero = torch.randn(half, features, generator=generator) * 0.8
    class_one = torch.randn(remainder, features, generator=generator) * 0.8

    class_zero[:, 0] -= 1.5
    class_one[:, 0] += 1.5
    if features > 1:
        class_zero[:, 1] -= 1.0
        class_one[:, 1] += 1.0

    x = torch.cat([class_zero, class_one], dim=0).float()
    y = torch.cat(
        [
            torch.zeros(half, dtype=torch.long),
            torch.ones(remainder, dtype=torch.long),
        ],
        dim=0,
    )

    permutation = torch.randperm(samples, generator=generator)
    return TensorDataset(x[permutation], y[permutation])


def train_val_split(
    dataset: TensorDataset,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[TensorDataset, TensorDataset]:
    """Split a TensorDataset into train and validation subsets."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")

    val_size = int(len(dataset) * val_fraction)
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, val_size], generator=generator)
