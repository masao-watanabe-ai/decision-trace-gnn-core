#!/usr/bin/env python
"""Train a DecisionTraceGNN on example traces and save artifacts.

Usage
-----
    python examples/train_example.py
    python examples/train_example.py --data examples/training_traces.json --output artifacts/example --epochs 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Support running directly from project root without installing
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dtgnn_core.training.config import TrainingConfig
from dtgnn_core.training.dataset import TraceGraphDataset, split_traces
from dtgnn_core.training.trainer import Trainer

_HERE = Path(__file__).parent
_DEFAULT_DATA = str(_HERE / "training_traces.json")
_DEFAULT_OUTPUT = "artifacts/example"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an example DecisionTraceGNN model")
    parser.add_argument("--data",   default=_DEFAULT_DATA,   help="Path to training traces JSON")
    parser.add_argument("--output", default=_DEFAULT_OUTPUT, help="Output directory for artifacts")
    parser.add_argument("--epochs", type=int, default=20,    help="Number of training epochs")
    parser.add_argument("--seed",   type=int, default=42,    help="Random seed")
    args = parser.parse_args()

    print(f"Loading {args.data} ...")
    with open(args.data) as f:
        raw_traces = json.load(f)
    print(f"  {len(raw_traces)} traces loaded")

    train_traces, val_traces, _ = split_traces(
        raw_traces, train_ratio=0.7, val_ratio=0.15, seed=args.seed
    )
    train_ds = TraceGraphDataset(train_traces)
    val_ds = TraceGraphDataset(val_traces, label_mapping=train_ds.label_mapping)

    print(f"\nLabel mapping : {train_ds.label_mapping}")
    print(f"Train / val   : {len(train_ds)} / {len(val_ds)} traces")
    print(f"Class counts  : {train_ds.class_counts()}")
    print()

    cfg = TrainingConfig(epochs=args.epochs, batch_size=4, seed=args.seed)
    trainer = Trainer(cfg, train_ds, val_dataset=val_ds if len(val_ds) > 0 else None)

    history = trainer.fit()

    # Print last 5 epochs
    for rec in history[-5:]:
        t = rec["train"]
        v = rec["val"]
        print(
            f"  Epoch {rec['epoch']:3d}  "
            f"loss={t['loss']:.4f}  acc={t['accuracy']:.4f}  f1={t['macro_f1']:.4f}  "
            f"| val_acc={v['accuracy']:.4f}"
        )

    out = Path(args.output)
    paths = trainer.save_artifacts(out)
    print(f"\nArtifacts saved → {out}/")
    for name in sorted(paths):
        print(f"  {name}")


if __name__ == "__main__":
    main()
