# PyTorch Starter

A small PyTorch learning project with two examples:

- A multilayer perceptron for a synthetic two-class dataset.
- A convolutional neural network for MNIST handwritten digit classification.

## Project Layout

```text
pytorch_starter/
  requirements.txt
  src/
    cnn_model.py
    dataset.py
    mnist_dataset.py
    model.py
    predict_mnist.py
    train.py
    train_mnist.py
  tests/
    test_model.py
```

## Setup

```powershell
cd C:\Users\12459\Documents\Codex\2026-05-30\pytorch_starter
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train

Synthetic two-class example:

```powershell
python -m src.train --epochs 20 --batch-size 64 --learning-rate 0.01
```

MNIST digit classifier:

```powershell
python -m src.train_mnist --epochs 3 --batch-size 64 --learning-rate 0.001
```

The MNIST script downloads the dataset to `data/`, prints validation accuracy
each epoch, evaluates the test set, and saves a checkpoint to
`checkpoints/mnist_cnn.pt`.

## Predict A Digit

After training the MNIST model, run prediction on an image file:

```powershell
python -m src.predict_mnist path\to\digit.png --checkpoint checkpoints\mnist_cnn.pt
```

## Run Tests

```powershell
pytest
```
