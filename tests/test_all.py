"""
Unit tests for model, dataset, and trainer.
"""

import pytest
import torch
import numpy as np
from torch.utils.data import DataLoader

from src.model import Classifier
from src.dataset import load_dataset, ClassificationDataset
from src.trainer import train_one_epoch, evaluate, accuracy


# ── Model tests ──────────────────────────────────────────────────────────────

class TestClassifier:
    def test_output_shape_binary(self):
        model = Classifier(input_dim=2, hidden_dims=[16], output_dim=2)
        x = torch.randn(8, 2)
        out = model(x)
        assert out.shape == (8, 2)

    def test_output_shape_multiclass(self):
        model = Classifier(input_dim=4, hidden_dims=[32, 16], output_dim=5)
        x = torch.randn(10, 4)
        out = model(x)
        assert out.shape == (10, 5)

    def test_all_activations(self):
        for act in ["relu", "tanh", "sigmoid", "leaky_relu"]:
            model = Classifier(2, [8], 2, activation=act)
            out = model(torch.randn(4, 2))
            assert out.shape == (4, 2), f"Failed for activation={act}"

    def test_invalid_activation(self):
        with pytest.raises(ValueError):
            Classifier(2, [8], 2, activation="swish_unknown")

    def test_predict_returns_class_indices(self):
        model = Classifier(2, [8], 2)
        x = torch.randn(5, 2)
        preds = model.predict(x)
        assert preds.shape == (5,)
        assert preds.max() < 2

    def test_predict_proba_sums_to_one(self):
        model = Classifier(2, [8], 2)
        x = torch.randn(5, 2)
        probs = model.predict_proba(x)
        assert torch.allclose(probs.sum(dim=1), torch.ones(5), atol=1e-5)

    def test_dropout_layer_present(self):
        model = Classifier(2, [16, 16], 2, dropout=0.3)
        has_dropout = any(isinstance(m, torch.nn.Dropout) for m in model.modules())
        assert has_dropout

    def test_no_dropout_by_default(self):
        model = Classifier(2, [16], 2)
        has_dropout = any(isinstance(m, torch.nn.Dropout) for m in model.modules())
        assert not has_dropout


# ── Dataset tests ─────────────────────────────────────────────────────────────

class TestDataset:
    @pytest.mark.parametrize("name", ["circles", "moons", "blobs", "linear"])
    def test_load_all_datasets(self, name):
        train_loader, val_loader, input_dim = load_dataset(name=name, n_samples=100, batch_size=16)
        assert input_dim == 2
        assert len(train_loader) > 0
        assert len(val_loader) > 0

    def test_batch_shape(self):
        train_loader, _, _ = load_dataset(n_samples=200, batch_size=32)
        X_batch, y_batch = next(iter(train_loader))
        assert X_batch.shape[1] == 2
        assert X_batch.dtype == torch.float32
        assert y_batch.dtype == torch.long

    def test_invalid_dataset_raises(self):
        with pytest.raises(ValueError):
            load_dataset(name="unknown_ds")

    def test_val_split_ratio(self):
        train_loader, val_loader, _ = load_dataset(n_samples=400, val_split=0.25)
        n_train = sum(len(b[1]) for b in train_loader)
        n_val = sum(len(b[1]) for b in val_loader)
        ratio = n_val / (n_train + n_val)
        assert abs(ratio - 0.25) < 0.05


# ── Trainer tests ─────────────────────────────────────────────────────────────

class TestTrainer:
    def _make_loader(self, n=64, batch=16):
        X = np.random.randn(n, 2).astype(np.float32)
        y = (X[:, 0] > 0).astype(int)
        ds = ClassificationDataset(X, y)
        return DataLoader(ds, batch_size=batch)

    def test_accuracy_perfect(self):
        logits = torch.tensor([[10.0, -10.0], [-10.0, 10.0]])
        labels = torch.tensor([0, 1])
        assert accuracy(logits, labels) == 1.0

    def test_accuracy_zero(self):
        logits = torch.tensor([[10.0, -10.0], [-10.0, 10.0]])
        labels = torch.tensor([1, 0])
        assert accuracy(logits, labels) == 0.0

    def test_train_one_epoch_runs(self):
        loader = self._make_loader()
        model = Classifier(2, [8], 2)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters())
        device = torch.device("cpu")
        metrics = train_one_epoch(model, loader, criterion, optimizer, device)
        assert "loss" in metrics and "acc" in metrics
        assert 0.0 <= metrics["acc"] <= 1.0

    def test_evaluate_runs(self):
        loader = self._make_loader()
        model = Classifier(2, [8], 2)
        criterion = torch.nn.CrossEntropyLoss()
        device = torch.device("cpu")
        metrics = evaluate(model, loader, criterion, device)
        assert "loss" in metrics and "acc" in metrics

    def test_loss_decreases_over_training(self):
        from src.trainer import train
        train_loader = self._make_loader(n=200, batch=32)
        val_loader = self._make_loader(n=64, batch=32)
        model = Classifier(2, [32, 32], 2, activation="relu")
        history = train(model, train_loader, val_loader, epochs=50, lr=0.01, verbose=False)
        first_loss = history["train_loss"][0]
        last_loss = history["train_loss"][-1]
        assert last_loss < first_loss, "Loss should decrease over training"
