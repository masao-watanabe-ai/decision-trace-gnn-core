"""DecisionPredictor — loads from save_artifacts() and runs next-decision inference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

from dtgnn_core.features.encoder import FEATURE_SCHEMA_VERSION, FeatureEncoder
from dtgnn_core.graph.builder import TraceGraphBuilder
from dtgnn_core.graph.pyg_adapter import PyGAdapter
from dtgnn_core.models.graphsage import DecisionTraceGNN, GraphSAGEConfig


# ---------------------------------------------------------------------------
# Custom exception hierarchy
# ---------------------------------------------------------------------------

class InferenceError(Exception):
    """Base class for all inference-layer errors."""


class ModelLoadError(InferenceError):
    """Artifact file is missing or state dict cannot be loaded."""


class ConfigError(InferenceError):
    """Feature schema version mismatch or missing label mapping."""


# ---------------------------------------------------------------------------
# Shared internal helpers  (re-used by embedder.py and anomaly.py)
# ---------------------------------------------------------------------------

def _load_artifacts(
    artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, int], dict[str, Any]]:
    """Return (model_config, label_mapping, feature_info) from an artifact dir.

    Raises
    ------
    ModelLoadError
        When any required file is absent.
    ConfigError
        When feature_schema_version is absent or mismatched, or when
        label_mapping is empty.
    """
    def _read(name: str) -> dict[str, Any]:
        p = artifact_dir / name
        if not p.exists():
            raise ModelLoadError(f"Required artifact not found: {p}")
        with open(p) as f:
            return json.load(f)

    model_cfg: dict[str, Any] = _read("model_config.json")
    label_mapping: dict[str, int] = _read("label_mapping.json")
    feature_info: dict[str, Any] = _read("feature_info.json")

    # Feature schema version guard
    stored = feature_info.get("feature_schema_version")
    if stored is None:
        raise ConfigError(
            "feature_info.json is missing 'feature_schema_version'. "
            "Re-train with the current library version to regenerate artifacts."
        )
    if stored != FEATURE_SCHEMA_VERSION:
        raise ConfigError(
            f"Feature schema version mismatch: "
            f"artifact={stored!r}, current={FEATURE_SCHEMA_VERSION!r}. "
            "Re-train the model to resolve."
        )

    # Label mapping must be non-empty for classification
    if not label_mapping:
        raise ConfigError(
            "label_mapping.json is empty — cannot classify without a label mapping. "
            "Re-train with labelled traces."
        )

    return model_cfg, label_mapping, feature_info


def _load_model(artifact_dir: Path, model_cfg: dict[str, Any]) -> DecisionTraceGNN:
    """Reconstruct DecisionTraceGNN and load state dict from model.pt."""
    gnn_cfg = GraphSAGEConfig.from_dict(model_cfg)
    model = DecisionTraceGNN(gnn_cfg)
    weights_path = artifact_dir / "model.pt"
    if not weights_path.exists():
        raise ModelLoadError(f"model.pt not found in {artifact_dir}")
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _raw_to_data(raw_trace: dict[str, Any], adapter: PyGAdapter) -> Data:
    """raw dict → CanonicalTrace → PyG Data (no label).

    Raises TraceValidationError if the trace fails schema validation.
    """
    builder = TraceGraphBuilder(mode="semantic_enriched")
    canonical = builder.from_raw(raw_trace)
    return adapter.to_data(canonical, y=None)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class DecisionPredictor:
    """Run next-decision prediction from a trained artifact directory.

    Parameters
    ----------
    model:
        Trained DecisionTraceGNN in eval mode.
    label_mapping:
        str → int mapping used during training.
    artifact_dir:
        Artifact directory path (stored for introspection only).
    """

    def __init__(
        self,
        model: DecisionTraceGNN,
        label_mapping: dict[str, int],
        artifact_dir: Path | None = None,
    ) -> None:
        self._model = model
        self._label_mapping = label_mapping
        self._inv_label: dict[int, str] = {v: k for k, v in label_mapping.items()}
        self._adapter = PyGAdapter(encoder=FeatureEncoder())
        self.artifact_dir = artifact_dir

    @classmethod
    def from_artifacts(cls, artifact_dir: str | Path) -> DecisionPredictor:
        """Restore predictor from a Trainer.save_artifacts() directory."""
        base = Path(artifact_dir)
        model_cfg, label_mapping, _ = _load_artifacts(base)
        model = _load_model(base, model_cfg)
        return cls(model, label_mapping, artifact_dir=base)

    # backward-compat alias
    from_pretrained = from_artifacts

    @torch.no_grad()
    def predict_next_decision(self, raw_trace: dict[str, Any]) -> dict[str, Any]:
        """Predict next decision probabilities for a raw trace dict.

        Output format
        -------------
        {
          "trace_id": str,
          "task": "next_decision_prediction",
          "model_version": "0.1.0",
          "predictions": [
            {"label": str, "score": float},   # sorted by score descending
            ...
          ]
        }

        Raises
        ------
        TraceValidationError
            When the raw trace fails schema validation.
        """
        data = _raw_to_data(raw_trace, self._adapter)
        out = self._model(data)
        probs = out.probabilities().squeeze(0).tolist()

        predictions = sorted(
            [
                {"label": self._inv_label[i], "score": round(float(p), 6)}
                for i, p in enumerate(probs)
                if i in self._inv_label
            ],
            key=lambda x: x["score"],
            reverse=True,
        )

        trace_id = getattr(data, "trace_id", raw_trace.get("trace_id", "unknown"))
        return {
            "trace_id": trace_id,
            "task": "next_decision_prediction",
            "model_version": "0.1.0",
            "predictions": predictions,
        }
