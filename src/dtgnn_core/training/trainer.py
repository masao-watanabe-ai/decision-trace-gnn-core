"""Trainer — wraps training loop, evaluation, and artifact saving."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from dtgnn_core.models.graphsage import DecisionTraceGNN, GraphSAGEConfig
from dtgnn_core.training.config import TrainingConfig
from dtgnn_core.training.dataset import TraceGraphDataset
from dtgnn_core.training.metrics import accuracy, macro_f1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(
    dataset: TraceGraphDataset,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Inverse-frequency class weights as a float Tensor of shape [num_classes]."""
    counts = dataset.class_counts()
    num_classes = dataset.num_classes
    total = sum(counts.values())
    weights = []
    for c in range(num_classes):
        cnt = counts.get(c, 0)
        weights.append(total / (num_classes * cnt) if cnt > 0 else 1.0)
    return torch.tensor(weights, dtype=torch.float, device=device)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Manages the full training lifecycle for DecisionTraceGNN.

    Parameters
    ----------
    config:
        Flat training configuration (hyper-params, paths, etc.).
    dataset:
        Labelled dataset built from raw traces.
    val_dataset:
        Optional held-out validation set.
    device:
        Target device.  Defaults to CPU.
    """

    def __init__(
        self,
        config: TrainingConfig,
        dataset: TraceGraphDataset,
        val_dataset: TraceGraphDataset | None = None,
        *,
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.val_dataset = val_dataset
        self.device = device or torch.device("cpu")

        set_seed(config.seed)

        # Build model from config
        model_ref = config.model
        num_classes = dataset.num_classes if dataset.num_classes > 0 else model_ref.num_classes
        gnn_cfg = GraphSAGEConfig(
            in_channels=model_ref.in_channels,
            hidden_dim=model_ref.hidden_dim,
            num_layers=model_ref.num_layers,
            dropout=model_ref.dropout,
            num_classes=num_classes,
            pooling=model_ref.pooling,
            task=config.task,
        )
        self.model = DecisionTraceGNN(gnn_cfg).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate
        )

        # Loss — optionally weighted
        if config.class_weighting and len(dataset) > 0:
            weights = compute_class_weights(dataset, device=self.device)
        else:
            weights = None
        self.criterion = torch.nn.CrossEntropyLoss(weight=weights)

        self._history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------

    def train_one_epoch(self) -> dict[str, float]:
        """Run one epoch over the training dataset.

        Returns a dict with "loss", "accuracy", "macro_f1".
        """
        self.model.train()
        loader = DataLoader(
            self.dataset.to_list(),
            batch_size=self.config.batch_size,
            shuffle=True,
        )

        all_preds: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        total_loss = 0.0
        n_batches = 0

        for batch in loader:
            batch = batch.to(self.device)
            if batch.y is None:
                continue
            # Filter samples that have a label
            mask = batch.y >= 0
            if mask.sum() == 0:
                continue

            self.optimizer.zero_grad()
            out = self.model(batch)
            logits = out.logits[mask]
            labels = batch.y[mask]
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            all_preds.append(logits.argmax(dim=-1).detach().cpu())
            all_labels.append(labels.detach().cpu())

        if n_batches == 0:
            return {"loss": 0.0, "accuracy": 0.0, "macro_f1": 0.0}

        preds_cat = torch.cat(all_preds)
        labels_cat = torch.cat(all_labels)
        return {
            "loss": total_loss / n_batches,
            "accuracy": accuracy(preds_cat, labels_cat),
            "macro_f1": macro_f1(preds_cat, labels_cat, self.model.config.num_classes),
        }

    @torch.no_grad()
    def evaluate(self, dataset: TraceGraphDataset | None = None) -> dict[str, float]:
        """Evaluate on *dataset* (defaults to val_dataset).

        Returns a dict with "loss", "accuracy", "macro_f1".
        """
        ds = dataset or self.val_dataset
        if ds is None or len(ds) == 0:
            return {"loss": 0.0, "accuracy": 0.0, "macro_f1": 0.0}

        self.model.eval()
        loader = DataLoader(ds.to_list(), batch_size=self.config.batch_size)

        all_preds: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        total_loss = 0.0
        n_batches = 0

        for batch in loader:
            batch = batch.to(self.device)
            if batch.y is None:
                continue
            mask = batch.y >= 0
            if mask.sum() == 0:
                continue

            out = self.model(batch)
            logits = out.logits[mask]
            labels = batch.y[mask]
            loss = self.criterion(logits, labels)

            total_loss += loss.item()
            n_batches += 1
            all_preds.append(logits.argmax(dim=-1).cpu())
            all_labels.append(labels.cpu())

        if n_batches == 0:
            return {"loss": 0.0, "accuracy": 0.0, "macro_f1": 0.0}

        preds_cat = torch.cat(all_preds)
        labels_cat = torch.cat(all_labels)
        return {
            "loss": total_loss / n_batches,
            "accuracy": accuracy(preds_cat, labels_cat),
            "macro_f1": macro_f1(preds_cat, labels_cat, self.model.config.num_classes),
        }

    def fit(self) -> list[dict[str, Any]]:
        """Run full training for config.epochs epochs.

        Returns the per-epoch history list.
        """
        self._history = []
        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self.train_one_epoch()
            val_metrics = self.evaluate()
            record: dict[str, Any] = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
            self._history.append(record)
        return self._history

    # ------------------------------------------------------------------
    # Artifact saving
    # ------------------------------------------------------------------

    def save_artifacts(self, output_dir: str | Path) -> dict[str, Path]:
        """Save model weights and configuration to *output_dir*.

        Written files
        -------------
        model.pt               — state_dict
        model_config.json      — GraphSAGEConfig dict
        training_config.json   — TrainingConfig dict
        label_mapping.json     — str → int label mapping
        metrics.json           — training history
        feature_info.json      — feature dimension metadata
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        paths: dict[str, Path] = {}

        # Model weights
        p = out / "model.pt"
        torch.save(self.model.state_dict(), p)
        paths["model.pt"] = p

        # Model config
        p = out / "model_config.json"
        p.write_text(json.dumps(self.model.get_config(), indent=2))
        paths["model_config.json"] = p

        # Training config
        p = out / "training_config.json"
        p.write_text(json.dumps(self.config.to_dict(), indent=2))
        paths["training_config.json"] = p

        # Label mapping
        p = out / "label_mapping.json"
        p.write_text(json.dumps(self.dataset.label_mapping, indent=2))
        paths["label_mapping.json"] = p

        # Training history / metrics
        p = out / "metrics.json"
        p.write_text(json.dumps(self._history, indent=2))
        paths["metrics.json"] = p

        # Feature info
        from dtgnn_core.features.encoder import FEATURE_SCHEMA_VERSION
        feature_info = {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "node_feature_dim": self.model.config.in_channels,
            "num_classes": self.model.config.num_classes,
            "label_mapping": self.dataset.label_mapping,
        }
        p = out / "feature_info.json"
        p.write_text(json.dumps(feature_info, indent=2))
        paths["feature_info.json"] = p

        return paths
