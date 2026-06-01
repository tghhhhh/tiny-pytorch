import torch

from src.cnn_model import MNISTCNN
from src.dataset import make_blobs
from src.model import MLPClassifier


def test_model_output_shape():
    model = MLPClassifier(input_dim=2, hidden_dim=8, output_dim=2)
    x = torch.randn(4, 2)

    logits = model(x)

    assert logits.shape == (4, 2)


def test_dataset_shapes():
    dataset = make_blobs(samples=12, features=3, seed=123)
    x, y = dataset.tensors

    assert x.shape == (12, 3)
    assert y.shape == (12,)
    assert set(y.tolist()) == {0, 1}


def test_mnist_cnn_output_shape():
    model = MNISTCNN()
    x = torch.randn(4, 1, 28, 28)

    logits = model(x)

    assert logits.shape == (4, 10)
