"""Session-scoped fixtures shared across unit and integration tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dtgnn_core.training.config import TrainingConfig
from dtgnn_core.training.dataset import TraceGraphDataset
from dtgnn_core.training.trainer import Trainer

_FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def raw_training_traces() -> list[dict]:
    with open(_FIXTURES / "training_traces.json") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory, raw_training_traces):
    """Minimal trained artifact directory (1 epoch, hidden_dim=16)."""
    out = tmp_path_factory.mktemp("artifacts")
    cfg = TrainingConfig(epochs=1, batch_size=4, seed=0)
    cfg.model.hidden_dim = 16
    cfg.model.num_layers = 1
    ds = TraceGraphDataset(raw_training_traces)
    trainer = Trainer(cfg, ds)
    trainer.fit()
    trainer.save_artifacts(out)
    return out


@pytest.fixture(scope="session")
def sample_trace() -> dict:
    """A single valid raw trace for inference smoke tests."""
    with open(_FIXTURES / "trace.json") as f:
        return json.load(f)
