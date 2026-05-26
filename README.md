# PyTorch Classifier Studio

A clean, modular PyTorch project for training neural network classifiers on 2D synthetic datasets — built for experimentation, learning, and extension.

---

## Features

- Flexible feedforward classifier with configurable depth, width, and activation
- Four built-in datasets: `circles`, `moons`, `blobs`, `linear`
- Full training loop with validation, loss/accuracy history
- Decision boundary visualization
- CLI training script with argparse
- Checkpoint saving and loading
- Unit tests with pytest

---

## Project Structure

```
pytorch-classifier/
├── src/
│   ├── __init__.py       # Public API
│   ├── model.py          # Classifier network
│   ├── dataset.py        # Dataset loading & DataLoaders
│   ├── trainer.py        # Training & evaluation loops
│   ├── plots.py          # Visualization utilities
│   └── checkpoint.py     # Save / load checkpoints
├── tests/
│   └── test_all.py       # pytest unit tests
├── outputs/              # Generated plots and checkpoints (git-ignored)
├── train.py              # CLI training entry point
├── evaluate.py           # Evaluation / inference script
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# Clone and install dependencies
git clone https://github.com/YOUR_USERNAME/pytorch-classifier.git
cd pytorch-classifier
pip install -r requirements.txt
```

---

## Training

```bash
# Basic — circles dataset, 2 hidden layers, Adam
python train.py

# Custom configuration
python train.py \
  --dataset moons \
  --n-samples 600 \
  --noise 0.2 \
  --layers 3 \
  --units 64 \
  --activation relu \
  --epochs 150 \
  --lr 0.01 \
  --optimizer adam \
  --batch-size 32

# All options
python train.py --help
```

Outputs are saved to `outputs/`:
- `checkpoint.pt` — model weights + config + history
- `training_curves.png` — loss and accuracy plots
- `decision_boundary.png` — 2D decision boundary

---

## Evaluation

```bash
# Evaluate checkpoint on validation set
python evaluate.py --checkpoint outputs/checkpoint.pt

# Run inference on a CSV of features (no header, 2 columns)
python evaluate.py --checkpoint outputs/checkpoint.pt --csv data/my_data.csv
```

---

## Programmatic API

```python
from src import Classifier, load_dataset, train, plot_training_curves, plot_decision_boundary

# Load data
train_loader, val_loader, input_dim = load_dataset(
    name="moons", n_samples=400, noise=0.15, batch_size=32
)

# Build model
model = Classifier(
    input_dim=input_dim,
    hidden_dims=[64, 64],
    output_dim=2,
    activation="relu",
    dropout=0.1,
)

# Train
history = train(model, train_loader, val_loader, epochs=100, lr=0.01)

# Visualize
plot_training_curves(history, save_path="outputs/curves.png")
plot_decision_boundary(model, X, y, save_path="outputs/boundary.png")
```

---

## Tests

```bash
pytest tests/ -v
```

---

## CLI Reference

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `circles` | `circles`, `moons`, `blobs`, `linear` |
| `--n-samples` | `400` | Number of samples |
| `--noise` | `0.15` | Dataset noise level |
| `--layers` | `2` | Number of hidden layers |
| `--units` | `64` | Units per hidden layer |
| `--activation` | `relu` | `relu`, `tanh`, `sigmoid`, `leaky_relu` |
| `--dropout` | `0.0` | Dropout probability |
| `--epochs` | `100` | Training epochs |
| `--lr` | `0.01` | Learning rate |
| `--batch-size` | `32` | Mini-batch size |
| `--optimizer` | `adam` | `adam`, `sgd`, `rmsprop` |
| `--save-dir` | `outputs` | Output directory |
| `--no-plots` | — | Skip saving plots |

---

## License

MIT
