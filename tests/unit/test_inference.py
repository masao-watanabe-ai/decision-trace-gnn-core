"""Unit tests for inference layer: predictor, embedder, anomaly scorer."""
from __future__ import annotations

import json
import shutil

import pytest

from dtgnn_core.features.encoder import FEATURE_SCHEMA_VERSION
from dtgnn_core.inference.anomaly import AnomalyScorer
from dtgnn_core.inference.embedder import TraceEmbedder
from dtgnn_core.inference.predictor import (
    ConfigError,
    DecisionPredictor,
    ModelLoadError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _corrupt_feature_version(artifact_dir, tmp_path):
    """Copy artifact_dir and set feature_schema_version to an unknown value."""
    bad = tmp_path / "bad_schema"
    shutil.copytree(artifact_dir, bad)
    p = bad / "feature_info.json"
    info = json.loads(p.read_text())
    info["feature_schema_version"] = "999.0.0-incompatible"
    p.write_text(json.dumps(info))
    return bad


def _remove_feature_version(artifact_dir, tmp_path):
    """Copy artifact_dir and remove feature_schema_version key."""
    bad = tmp_path / "no_version"
    shutil.copytree(artifact_dir, bad)
    p = bad / "feature_info.json"
    info = json.loads(p.read_text())
    info.pop("feature_schema_version", None)
    p.write_text(json.dumps(info))
    return bad


def _empty_label_mapping(artifact_dir, tmp_path):
    """Copy artifact_dir and empty the label_mapping.json."""
    bad = tmp_path / "empty_labels"
    shutil.copytree(artifact_dir, bad)
    (bad / "label_mapping.json").write_text("{}")
    return bad


def _remove_model_pt(artifact_dir, tmp_path):
    """Copy artifact_dir and delete model.pt."""
    bad = tmp_path / "no_model"
    shutil.copytree(artifact_dir, bad)
    (bad / "model.pt").unlink()
    return bad


# ---------------------------------------------------------------------------
# DecisionPredictor
# ---------------------------------------------------------------------------

class TestDecisionPredictor:
    def test_from_artifacts_succeeds(self, artifact_dir):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        assert isinstance(predictor, DecisionPredictor)

    def test_from_pretrained_alias(self, artifact_dir):
        predictor = DecisionPredictor.from_pretrained(artifact_dir)
        assert isinstance(predictor, DecisionPredictor)

    def test_predict_returns_dict(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        assert isinstance(result, dict)

    def test_predict_has_required_keys(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        assert "trace_id" in result
        assert "task" in result
        assert "model_version" in result
        assert "predictions" in result

    def test_task_is_next_decision_prediction(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        assert result["task"] == "next_decision_prediction"

    def test_predictions_is_list(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        assert isinstance(result["predictions"], list)

    def test_predictions_have_label_and_score(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        for pred in result["predictions"]:
            assert "label" in pred
            assert "score" in pred
            assert isinstance(pred["label"], str)
            assert isinstance(pred["score"], float)

    def test_predictions_sorted_descending(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        scores = [p["score"] for p in result["predictions"]]
        assert scores == sorted(scores, reverse=True)

    def test_scores_sum_to_approx_one(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        total = sum(p["score"] for p in result["predictions"])
        assert abs(total - 1.0) < 1e-4

    def test_scores_in_zero_one(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        for pred in result["predictions"]:
            assert 0.0 <= pred["score"] <= 1.0

    def test_trace_id_preserved(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        assert result["trace_id"] == sample_trace["trace_id"]

    def test_model_version_string(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        assert isinstance(result["model_version"], str)

    def test_prediction_labels_match_label_mapping(self, artifact_dir, sample_trace):
        predictor = DecisionPredictor.from_artifacts(artifact_dir)
        result = predictor.predict_next_decision(sample_trace)
        labels = {p["label"] for p in result["predictions"]}
        assert labels <= set(predictor._label_mapping.keys())

    # Error cases

    def test_missing_model_pt_raises_model_load_error(self, artifact_dir, tmp_path):
        bad = _remove_model_pt(artifact_dir, tmp_path)
        with pytest.raises(ModelLoadError):
            DecisionPredictor.from_artifacts(bad)

    def test_missing_artifact_dir_raises_model_load_error(self, tmp_path):
        with pytest.raises(ModelLoadError):
            DecisionPredictor.from_artifacts(tmp_path / "does_not_exist")

    def test_schema_version_mismatch_raises_config_error(self, artifact_dir, tmp_path):
        bad = _corrupt_feature_version(artifact_dir, tmp_path)
        with pytest.raises(ConfigError, match="version mismatch"):
            DecisionPredictor.from_artifacts(bad)

    def test_missing_schema_version_raises_config_error(self, artifact_dir, tmp_path):
        bad = _remove_feature_version(artifact_dir, tmp_path)
        with pytest.raises(ConfigError):
            DecisionPredictor.from_artifacts(bad)

    def test_empty_label_mapping_raises_config_error(self, artifact_dir, tmp_path):
        bad = _empty_label_mapping(artifact_dir, tmp_path)
        with pytest.raises(ConfigError, match="label_mapping"):
            DecisionPredictor.from_artifacts(bad)


# ---------------------------------------------------------------------------
# TraceEmbedder
# ---------------------------------------------------------------------------

class TestTraceEmbedder:
    def test_from_artifacts_succeeds(self, artifact_dir):
        embedder = TraceEmbedder.from_artifacts(artifact_dir)
        assert isinstance(embedder, TraceEmbedder)

    def test_embed_returns_dict(self, artifact_dir, sample_trace):
        embedder = TraceEmbedder.from_artifacts(artifact_dir)
        result = embedder.embed_trace(sample_trace)
        assert isinstance(result, dict)

    def test_embed_has_required_keys(self, artifact_dir, sample_trace):
        embedder = TraceEmbedder.from_artifacts(artifact_dir)
        result = embedder.embed_trace(sample_trace)
        assert "trace_id" in result
        assert "task" in result
        assert "embedding_dim" in result
        assert "embedding" in result

    def test_task_is_trace_embedding(self, artifact_dir, sample_trace):
        embedder = TraceEmbedder.from_artifacts(artifact_dir)
        result = embedder.embed_trace(sample_trace)
        assert result["task"] == "trace_embedding"

    def test_embedding_is_list_of_floats(self, artifact_dir, sample_trace):
        embedder = TraceEmbedder.from_artifacts(artifact_dir)
        result = embedder.embed_trace(sample_trace)
        assert isinstance(result["embedding"], list)
        assert all(isinstance(v, float) for v in result["embedding"])

    def test_embedding_dim_matches_list_length(self, artifact_dir, sample_trace):
        embedder = TraceEmbedder.from_artifacts(artifact_dir)
        result = embedder.embed_trace(sample_trace)
        assert result["embedding_dim"] == len(result["embedding"])

    def test_embedding_dim_matches_model_hidden_dim(self, artifact_dir, sample_trace):
        embedder = TraceEmbedder.from_artifacts(artifact_dir)
        result = embedder.embed_trace(sample_trace)
        assert result["embedding_dim"] == embedder._model.config.hidden_dim

    def test_trace_id_preserved(self, artifact_dir, sample_trace):
        embedder = TraceEmbedder.from_artifacts(artifact_dir)
        result = embedder.embed_trace(sample_trace)
        assert result["trace_id"] == sample_trace["trace_id"]

    def test_schema_version_mismatch_raises_config_error(self, artifact_dir, tmp_path):
        bad = _corrupt_feature_version(artifact_dir, tmp_path)
        with pytest.raises(ConfigError):
            TraceEmbedder.from_artifacts(bad)

    def test_missing_model_pt_raises_model_load_error(self, artifact_dir, tmp_path):
        bad = _remove_model_pt(artifact_dir, tmp_path)
        with pytest.raises(ModelLoadError):
            TraceEmbedder.from_artifacts(bad)


# ---------------------------------------------------------------------------
# AnomalyScorer
# ---------------------------------------------------------------------------

class TestAnomalyScorer:
    def test_from_artifacts_succeeds(self, artifact_dir):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        assert isinstance(scorer, AnomalyScorer)

    def test_score_returns_dict(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        result = scorer.score_anomaly(sample_trace)
        assert isinstance(result, dict)

    def test_score_has_required_keys(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        result = scorer.score_anomaly(sample_trace)
        assert "trace_id" in result
        assert "task" in result
        assert "anomaly_score" in result
        assert "is_anomalous" in result
        assert "anomalous_nodes" in result
        assert "method" in result

    def test_task_is_anomaly_detection(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        result = scorer.score_anomaly(sample_trace)
        assert result["task"] == "anomaly_detection"

    def test_anomaly_score_in_zero_one(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        result = scorer.score_anomaly(sample_trace)
        assert 0.0 <= result["anomaly_score"] <= 1.0

    def test_is_anomalous_is_bool(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        result = scorer.score_anomaly(sample_trace)
        assert isinstance(result["is_anomalous"], bool)

    def test_anomalous_nodes_is_list(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        result = scorer.score_anomaly(sample_trace)
        assert isinstance(result["anomalous_nodes"], list)

    def test_method_is_string(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        result = scorer.score_anomaly(sample_trace)
        assert isinstance(result["method"], str)

    def test_threshold_zero_always_anomalous(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir, threshold=0.0)
        result = scorer.score_anomaly(sample_trace)
        assert result["is_anomalous"] is True

    def test_threshold_one_never_anomalous(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir, threshold=1.0)
        result = scorer.score_anomaly(sample_trace)
        assert result["is_anomalous"] is False

    def test_trace_id_preserved(self, artifact_dir, sample_trace):
        scorer = AnomalyScorer.from_artifacts(artifact_dir)
        result = scorer.score_anomaly(sample_trace)
        assert result["trace_id"] == sample_trace["trace_id"]

    def test_schema_version_mismatch_raises_config_error(self, artifact_dir, tmp_path):
        bad = _corrupt_feature_version(artifact_dir, tmp_path)
        with pytest.raises(ConfigError):
            AnomalyScorer.from_artifacts(bad)

    def test_missing_model_pt_raises_model_load_error(self, artifact_dir, tmp_path):
        bad = _remove_model_pt(artifact_dir, tmp_path)
        with pytest.raises(ModelLoadError):
            AnomalyScorer.from_artifacts(bad)


# ---------------------------------------------------------------------------
# Cross-class consistency
# ---------------------------------------------------------------------------

class TestCrossClassConsistency:
    def test_all_classes_load_same_trace_id(self, artifact_dir, sample_trace):
        pred = DecisionPredictor.from_artifacts(artifact_dir).predict_next_decision(sample_trace)
        emb = TraceEmbedder.from_artifacts(artifact_dir).embed_trace(sample_trace)
        anm = AnomalyScorer.from_artifacts(artifact_dir).score_anomaly(sample_trace)
        assert pred["trace_id"] == emb["trace_id"] == anm["trace_id"]

    def test_feature_schema_version_in_artifact(self, artifact_dir):
        info = json.loads((artifact_dir / "feature_info.json").read_text())
        assert info["feature_schema_version"] == FEATURE_SCHEMA_VERSION
