from __future__ import annotations

from torch.utils.data import DataLoader, random_split


def build_mnist_loaders(
    data_dir: str = "data",
    batch_size: int = 64,
    val_fraction: float = 0.1,
    seed: int = 42,
    download: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, validation, and test DataLoaders for MNIST."""
    import torch
    from torchvision import datasets, transforms

    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_full = datasets.MNIST(
        root=data_dir,
        train=True,
        transform=transform,
        download=download,
    )
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        transform=transform,
        download=download,
    )

    val_size = int(len(train_full) * val_fraction)
    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        train_full,
        [train_size, val_size],
        generator=generator,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    return train_loader, val_loader, test_loader
