from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.cnn_model import MNISTCNN


def load_image(path: str):
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    image = Image.open(path)
    return transform(image).unsqueeze(0)


def predict(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    model = MNISTCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = load_image(args.image).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(image), dim=1).squeeze(0)

    digit = int(probabilities.argmax().item())
    confidence = float(probabilities[digit].item())
    print(f"digit={digit} confidence={confidence:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict a digit from a 28x28-like image.")
    parser.add_argument("image", help="Path to an image containing one handwritten digit.")
    parser.add_argument("--checkpoint", default="checkpoints/mnist_cnn.pt")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    if not Path(parsed_args.checkpoint).exists():
        raise SystemExit("Checkpoint not found. Train the MNIST model first.")
    predict(parsed_args)
