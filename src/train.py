from __future__ import annotations

import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import make_blobs, train_val_split
from src.model import MLPClassifier


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            predictions = model(x).argmax(dim=1)
            correct += (predictions == y).sum().item()
            total += y.numel()

    return correct / total


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    dataset = make_blobs(samples=args.samples, features=args.features, seed=args.seed)
    train_dataset, val_dataset = train_val_split(dataset, seed=args.seed)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    model = MLPClassifier(input_dim=args.features, hidden_dim=args.hidden_dim).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_accuracy = accuracy(model, val_loader, device)
        print(
            f"epoch={epoch:02d} "
            f"loss={train_loss:.4f} "
            f"val_accuracy={val_accuracy:.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small PyTorch classifier.")
    parser.add_argument("--samples", type=int, default=1_000)
    parser.add_argument("--features", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
