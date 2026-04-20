"""AnomalyScorer — entropy-based trace anomaly detection (v0.1 simple method)."""
from __future__ import annotations

import math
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

_DEFAULT_THRESHOLD: float = 0.5


class AnomalyScorer:
    """Score trace anomaly using normalised Shannon entropy of class probabilities.

    Method (v0.1)
    -------------
    anomaly_score = H(p) / log(K)   ∈ [0, 1]

    where H(p) is the entropy of the softmax output and K is the number of
    classes.  Score 0 → highly confident prediction (normal);
    score 1 → uniform distribution over all classes (maximally anomalous).

    Parameters
    ----------
    model:
        Trained DecisionTraceGNN in eval mode.
    threshold:
        Scores above this are flagged as anomalous.  Default 0.5.
    """

    def __init__(
        self,
        model: DecisionTraceGNN,
        *,
        threshold: float = _DEFAULT_THRESHOLD,
    ) -> None:
        self._model = model
        self._threshold = threshold
        self._adapter = PyGAdapter(encoder=FeatureEncoder())

    @classmethod
    def from_artifacts(
        cls,
        artifact_dir: str | Path,
        *,
        threshold: float = _DEFAULT_THRESHOLD,
    ) -> AnomalyScorer:
        """Restore scorer from a Trainer.save_artifacts() directory."""
        base = Path(artifact_dir)
        model_cfg, _, _ = _load_artifacts(base)
        model = _load_model(base, model_cfg)
        return cls(model, threshold=threshold)

    @torch.no_grad()
    def score_anomaly(self, raw_trace: dict[str, Any]) -> dict[str, Any]:
        """Score how anomalous a trace is.

        Output format
        -------------
        {
          "trace_id": str,
          "task": "anomaly_detection",
          "anomaly_score": float,      # ∈ [0, 1]
          "is_anomalous": bool,
          "anomalous_nodes": [],       # v0.1: graph-level only
          "method": "normalized_entropy"
        }

        Raises
        ------
        TraceValidationError
            When the raw trace fails schema validation.
        """
        data = _raw_to_data(raw_trace, self._adapter)
        out = self._model(data)
        probs = out.probabilities().squeeze(0)

        num_classes = probs.size(-1)
        if num_classes > 1:
            log_probs = probs.log().clamp(min=-1e9)
            entropy = float(-(probs * log_probs).sum().item())
            max_entropy = math.log(num_classes)
            score = float(entropy / max_entropy)
        else:
            score = 0.0

        score = round(max(0.0, min(1.0, score)), 6)
        trace_id = getattr(data, "trace_id", raw_trace.get("trace_id", "unknown"))
        return {
            "trace_id": trace_id,
            "task": "anomaly_detection",
            "anomaly_score": score,
            "is_anomalous": score > self._threshold,
            "anomalous_nodes": [],
            "method": "normalized_entropy",
        }
