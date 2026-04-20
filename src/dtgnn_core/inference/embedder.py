"""TraceEmbedder — graph-level embedding extraction from trained artifacts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from dtgnn_core.features.encoder import FeatureEncoder
from dtgnn_core.graph.pyg_adapter import PyGAdapter
from dtgnn_core.inference.predictor import (
    ModelLoadError,  # re-exported for callers  # noqa: F401
    _load_artifacts,
    _load_model,
    _raw_to_data,
)
from dtgnn_core.models.graphsage import DecisionTraceGNN


class TraceEmbedder:
    """Extract graph-level embedding vectors from a trained model.

    Parameters
    ----------
    model:
        Trained DecisionTraceGNN in eval mode.
    """

    def __init__(self, model: DecisionTraceGNN) -> None:
        self._model = model
        self._adapter = PyGAdapter(encoder=FeatureEncoder())

    @classmethod
    def from_artifacts(cls, artifact_dir: str | Path) -> TraceEmbedder:
        """Restore embedder from a Trainer.save_artifacts() directory."""
        base = Path(artifact_dir)
        model_cfg, _, _ = _load_artifacts(base)
        model = _load_model(base, model_cfg)
        return cls(model)

    @torch.no_grad()
    def embed_trace(self, raw_trace: dict[str, Any]) -> dict[str, Any]:
        """Embed a raw trace dict into a graph-level float vector.

        Output format
        -------------
        {
          "trace_id": str,
          "task": "trace_embedding",
          "embedding_dim": int,
          "embedding": [float, ...]
        }

        Raises
        ------
        TraceValidationError
            When the raw trace fails schema validation.
        """
        data = _raw_to_data(raw_trace, self._adapter)
        out = self._model(data)
        embedding = out.embedding.squeeze(0).tolist()

        trace_id = getattr(data, "trace_id", raw_trace.get("trace_id", "unknown"))
        return {
            "trace_id": trace_id,
            "task": "trace_embedding",
            "embedding_dim": len(embedding),
            "embedding": [round(float(v), 8) for v in embedding],
        }
