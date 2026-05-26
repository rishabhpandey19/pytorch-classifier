"""
Evaluate a saved checkpoint or run inference on new data.

Usage:
    python evaluate.py --checkpoint outputs/checkpoint.pt
    python evaluate.py --checkpoint outputs/checkpoint.pt --csv data/my_data.csv
"""

import argparse
import torch
import numpy as np
from pathlib import Path

from src import Classifier, load_dataset, evaluate, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a saved PyTorch classifier")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--csv", default=None, help="Optional CSV file with features (no header)")
    return parser.parse_args()


def rebuild_model_from_config(config: dict) -> Classifier:
    hidden_dims = [config["units"]] * config["layers"]
    return Classifier(
        input_dim=2,
        hidden_dims=hidden_dims,
        output_dim=2,
        activation=config.get("activation", "relu"),
        dropout=config.get("dropout", 0.0),
    )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ckpt["config"]

    model = rebuild_model_from_config(config)
    load_checkpoint(model, args.checkpoint, device=device)
    model.eval()
    model = model.to(device)

    if args.csv:
        X = np.loadtxt(args.csv, delimiter=",")
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        preds = model.predict(X_tensor).cpu().numpy()
        probs = model.predict_proba(X_tensor).cpu().numpy()
        print("\nPredictions:")
        for i, (p, prob) in enumerate(zip(preds, probs)):
            print(f"  Sample {i+1}: class={p}  proba={prob.tolist()}")
    else:
        # Re-evaluate on validation set from config
        _, val_loader, _ = load_dataset(
            name=config["dataset"],
            n_samples=config["n_samples"],
            noise=config["noise"],
            val_split=config["val_split"],
            batch_size=config["batch_size"],
        )
        import torch.nn as nn
        metrics = evaluate(model, val_loader, nn.CrossEntropyLoss(), device)
        print(f"\nValidation Results:")
        print(f"  Loss    : {metrics['loss']:.4f}")
        print(f"  Accuracy: {metrics['acc']:.1%}")

        history = ckpt.get("history", {})
        if history:
            best_val = max(history.get("val_acc", [0]))
            print(f"  Best val acc during training: {best_val:.1%}")


if __name__ == "__main__":
    main()
