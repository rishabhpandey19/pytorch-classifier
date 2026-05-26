"""
Entry point for training a PyTorch classification model.

Usage:
    python train.py --dataset circles --epochs 100 --lr 0.01
    python train.py --dataset moons --layers 3 --units 64 --optimizer adam
    python train.py --help
"""

import argparse
import torch
from pathlib import Path
from sklearn.datasets import make_circles, make_moons, make_blobs, make_classification
from sklearn.preprocessing import StandardScaler
import numpy as np

from src import (
    Classifier,
    load_dataset,
    train,
    plot_training_curves,
    plot_decision_boundary,
    save_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PyTorch Classification Trainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset
    parser.add_argument("--dataset", choices=["circles", "moons", "blobs", "linear"],
                        default="circles", help="Synthetic dataset to use")
    parser.add_argument("--n-samples", type=int, default=400, help="Number of training samples")
    parser.add_argument("--noise", type=float, default=0.15, help="Dataset noise level")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation fraction")

    # Architecture
    parser.add_argument("--layers", type=int, default=2, help="Number of hidden layers")
    parser.add_argument("--units", type=int, default=64, help="Units per hidden layer")
    parser.add_argument("--activation", choices=["relu", "tanh", "sigmoid", "leaky_relu"],
                        default="relu", help="Hidden activation function")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout probability")

    # Training
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--optimizer", choices=["adam", "sgd", "rmsprop"],
                        default="adam", help="Optimizer")

    # Output
    parser.add_argument("--save-dir", type=str, default="outputs", help="Directory for outputs")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving plots")
    parser.add_argument("--log-every", type=int, default=10, help="Print every N epochs")

    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*52}")
    print(f"  PyTorch Classifier Studio")
    print(f"{'='*52}")
    print(f"  Device   : {device}")
    print(f"  Dataset  : {args.dataset} (n={args.n_samples}, noise={args.noise})")
    print(f"  Arch     : {args.layers}x{args.units} [{args.activation}]")
    print(f"  Optimizer: {args.optimizer}  lr={args.lr}  epochs={args.epochs}")
    print(f"{'='*52}\n")

    # Load data
    train_loader, val_loader, input_dim = load_dataset(
        name=args.dataset,
        n_samples=args.n_samples,
        noise=args.noise,
        val_split=args.val_split,
        batch_size=args.batch_size,
    )

    # Build model
    hidden_dims = [args.units] * args.layers
    model = Classifier(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        output_dim=2,
        activation=args.activation,
        dropout=args.dropout,
    )
    print(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {n_params:,}\n")

    # Train
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        optimizer_name=args.optimizer,
        device=device,
        verbose=True,
        log_every=args.log_every,
    )

    # Save outputs
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_checkpoint(
        model=model,
        optimizer=torch.optim.Adam(model.parameters()),
        epoch=args.epochs,
        history=history,
        config=vars(args),
        path=str(save_dir / "checkpoint.pt"),
    )

    if not args.no_plots:
        plot_training_curves(history, save_path=str(save_dir / "training_curves.png"))

        # Re-generate raw data for boundary plot
        from src.dataset import DATASETS
        from sklearn.preprocessing import StandardScaler
        X_raw, y_raw = DATASETS[args.dataset](args.n_samples, args.noise)
        X_scaled = StandardScaler().fit_transform(X_raw)
        plot_decision_boundary(
            model, X_scaled, y_raw,
            device=device,
            title=f"{args.dataset.title()} — Decision Boundary",
            save_path=str(save_dir / "decision_boundary.png"),
        )

    best_val = max(history["val_acc"])
    print(f"\nDone. Best val accuracy: {best_val:.1%}")
    print(f"Outputs saved to: {save_dir}/")


if __name__ == "__main__":
    main()
