"""Integration tests for the dtgnn CLI."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest

from dtgnn_core.cli.main import (
    EXIT_CONFIG_ERROR,
    EXIT_MODEL_LOAD_ERROR,
    EXIT_RUNTIME_ERROR,
    EXIT_SUCCESS,
    EXIT_VALIDATION_ERROR,
    main,
)

_FIXTURES = Path(__file__).parent.parent / "fixtures"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _input_file(tmp_path: Path, raw: dict) -> str:
    p = tmp_path / "trace.json"
    p.write_text(json.dumps(raw))
    return str(p)


def _sample_trace() -> dict:
    with open(_FIXTURES / "trace.json") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------

class TestCLIPredict:
    def test_predict_exits_zero(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        code = main(["predict", "--input", inp, "--artifacts", str(artifact_dir)])
        assert code == EXIT_SUCCESS

    def test_predict_output_file_created(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "result.json")
        main(["predict", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        assert Path(out).exists()

    def test_predict_output_is_valid_json(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "result.json")
        main(["predict", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        data = json.loads(Path(out).read_text())
        assert isinstance(data, dict)

    def test_predict_output_has_predictions(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "result.json")
        main(["predict", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        data = json.loads(Path(out).read_text())
        assert "predictions" in data
        assert isinstance(data["predictions"], list)

    def test_predict_predictions_sorted_descending(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "result.json")
        main(["predict", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        data = json.loads(Path(out).read_text())
        scores = [p["score"] for p in data["predictions"]]
        assert scores == sorted(scores, reverse=True)

    def test_predict_missing_artifacts_returns_model_load_error(self, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        code = main(["predict", "--input", inp, "--artifacts", str(tmp_path / "no_such_dir")])
        assert code == EXIT_MODEL_LOAD_ERROR

    def test_predict_bad_json_input_returns_validation_error(self, artifact_dir, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json {{{")
        code = main(["predict", "--input", str(bad), "--artifacts", str(artifact_dir)])
        assert code == EXIT_VALIDATION_ERROR

    def test_predict_missing_input_file_returns_validation_error(self, artifact_dir, tmp_path):
        code = main([
            "predict",
            "--input", str(tmp_path / "ghost.json"),
            "--artifacts", str(artifact_dir),
        ])
        assert code == EXIT_VALIDATION_ERROR

    def test_predict_schema_mismatch_returns_config_error(self, artifact_dir, tmp_path):
        bad = tmp_path / "bad_schema"
        shutil.copytree(artifact_dir, bad)
        info_path = bad / "feature_info.json"
        info = json.loads(info_path.read_text())
        info["feature_schema_version"] = "999.0.0"
        info_path.write_text(json.dumps(info))
        inp = _input_file(tmp_path, _sample_trace())
        code = main(["predict", "--input", inp, "--artifacts", str(bad)])
        assert code == EXIT_CONFIG_ERROR

    def test_predict_empty_label_mapping_returns_config_error(self, artifact_dir, tmp_path):
        bad = tmp_path / "bad_labels"
        shutil.copytree(artifact_dir, bad)
        (bad / "label_mapping.json").write_text("{}")
        inp = _input_file(tmp_path, _sample_trace())
        code = main(["predict", "--input", inp, "--artifacts", str(bad)])
        assert code == EXIT_CONFIG_ERROR


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------

class TestCLIEmbed:
    def test_embed_exits_zero(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        code = main(["embed", "--input", inp, "--artifacts", str(artifact_dir)])
        assert code == EXIT_SUCCESS

    def test_embed_output_file_created(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "embedding.json")
        main(["embed", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        assert Path(out).exists()

    def test_embed_output_has_embedding(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "embedding.json")
        main(["embed", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        data = json.loads(Path(out).read_text())
        assert "embedding" in data
        assert "embedding_dim" in data
        assert data["embedding_dim"] == len(data["embedding"])

    def test_embed_task_field(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "embedding.json")
        main(["embed", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        data = json.loads(Path(out).read_text())
        assert data["task"] == "trace_embedding"

    def test_embed_missing_artifacts_returns_model_load_error(self, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        code = main(["embed", "--input", inp, "--artifacts", str(tmp_path / "no_such_dir")])
        assert code == EXIT_MODEL_LOAD_ERROR

    def test_embed_bad_json_returns_validation_error(self, artifact_dir, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("{bad")
        code = main(["embed", "--input", str(bad), "--artifacts", str(artifact_dir)])
        assert code == EXIT_VALIDATION_ERROR


# ---------------------------------------------------------------------------
# detect-anomaly
# ---------------------------------------------------------------------------

class TestCLIDetectAnomaly:
    def test_detect_anomaly_exits_zero(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        code = main(["detect-anomaly", "--input", inp, "--artifacts", str(artifact_dir)])
        assert code == EXIT_SUCCESS

    def test_detect_anomaly_output_file_created(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "anomaly.json")
        main(["detect-anomaly", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        assert Path(out).exists()

    def test_detect_anomaly_output_shape(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "anomaly.json")
        main(["detect-anomaly", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        data = json.loads(Path(out).read_text())
        assert "anomaly_score" in data
        assert "is_anomalous" in data
        assert "anomalous_nodes" in data
        assert "method" in data
        assert isinstance(data["is_anomalous"], bool)
        assert 0.0 <= data["anomaly_score"] <= 1.0

    def test_detect_anomaly_task_field(self, artifact_dir, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        out = str(tmp_path / "anomaly.json")
        main(["detect-anomaly", "--input", inp, "--artifacts", str(artifact_dir), "--output", out])
        data = json.loads(Path(out).read_text())
        assert data["task"] == "anomaly_detection"

    def test_detect_anomaly_missing_artifacts_returns_model_load_error(self, tmp_path):
        inp = _input_file(tmp_path, _sample_trace())
        code = main(["detect-anomaly", "--input", inp, "--artifacts", str(tmp_path / "none")])
        assert code == EXIT_MODEL_LOAD_ERROR

    def test_detect_anomaly_bad_json_returns_validation_error(self, artifact_dir, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("oops")
        code = main(["detect-anomaly", "--input", str(bad), "--artifacts", str(artifact_dir)])
        assert code == EXIT_VALIDATION_ERROR


# ---------------------------------------------------------------------------
# Exit code constants
# ---------------------------------------------------------------------------

class TestExitCodes:
    def test_exit_success_is_zero(self):
        assert EXIT_SUCCESS == 0

    def test_exit_validation_error(self):
        assert EXIT_VALIDATION_ERROR == 1

    def test_exit_model_load_error(self):
        assert EXIT_MODEL_LOAD_ERROR == 2

    def test_exit_runtime_error(self):
        assert EXIT_RUNTIME_ERROR == 3

    def test_exit_config_error(self):
        assert EXIT_CONFIG_ERROR == 4
