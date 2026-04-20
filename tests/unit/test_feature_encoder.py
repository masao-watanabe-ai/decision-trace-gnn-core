"""Unit tests for features/numeric.py, features/text.py, features/encoder.py,
and PyGAdapter encoder integration."""
from __future__ import annotations

import pytest

from dtgnn_core.features.encoder import FEATURE_SCHEMA_VERSION, FeatureEncoder
from dtgnn_core.features.numeric import (
    NUMERIC_FIELDS,
    extract_numeric_features,
    extract_numeric_payload,
)
from dtgnn_core.features.text import TextEncoder, ZeroTextEncoder
from dtgnn_core.schema.canonical_schema import CanonicalEdge, CanonicalNode, CanonicalTrace
from dtgnn_core.schema.enums import EDGE_TYPE_INDEX, NODE_TYPE_INDEX


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _node(
    node_type: str = "event",
    sequence_no: int = 1,
    payload: dict | None = None,
    **kwargs,
) -> CanonicalNode:
    return CanonicalNode(
        node_id=kwargs.pop("node_id", "e1"),
        node_type=node_type,
        sequence_no=sequence_no,
        timestamp=kwargs.pop("timestamp", "2026-04-20T09:00:00Z"),
        payload=payload or {},
        **kwargs,
    )


def _edge(
    edge_type: str = "follows",
    time_delta_sec: float | None = None,
    metadata: dict | None = None,
) -> CanonicalEdge:
    return CanonicalEdge(
        edge_id=f"e1->e2:{edge_type}",
        source="e1",
        target="e2",
        edge_type=edge_type,
        time_delta_sec=time_delta_sec,
        metadata=metadata or {},
    )


def _trace(*nodes: CanonicalNode, edges: list[CanonicalEdge] | None = None) -> CanonicalTrace:
    return CanonicalTrace(trace_id="t1", nodes=list(nodes), edges=edges or [])


_N = len(NUMERIC_FIELDS)


# ---------------------------------------------------------------------------
# ZeroTextEncoder
# ---------------------------------------------------------------------------

class TestZeroTextEncoder:
    def test_returns_list_of_zeros(self) -> None:
        enc = ZeroTextEncoder(output_dim=4)
        assert enc.encode("hello") == [0.0, 0.0, 0.0, 0.0]

    def test_output_dim_zero_returns_empty(self) -> None:
        enc = ZeroTextEncoder(output_dim=0)
        assert enc.encode("text") == []

    def test_output_dim_property(self) -> None:
        enc = ZeroTextEncoder(output_dim=8)
        assert enc.output_dim == 8

    def test_result_length_matches_output_dim(self) -> None:
        for dim in (0, 1, 16, 384):
            enc = ZeroTextEncoder(output_dim=dim)
            assert len(enc.encode("x")) == dim

    def test_satisfies_text_encoder_protocol(self) -> None:
        enc = ZeroTextEncoder(output_dim=4)
        assert isinstance(enc, TextEncoder)

    def test_input_ignored(self) -> None:
        enc = ZeroTextEncoder(output_dim=2)
        assert enc.encode("aaa") == enc.encode("zzz")


# ---------------------------------------------------------------------------
# extract_numeric_payload
# ---------------------------------------------------------------------------

class TestExtractNumericPayload:
    def test_all_missing_gives_zeros_and_all_flags(self) -> None:
        values, flags = extract_numeric_payload({})
        assert values == [0.0] * _N
        assert flags == [1.0] * _N

    def test_length_equals_numeric_fields(self) -> None:
        values, flags = extract_numeric_payload({"confidence": 0.9})
        assert len(values) == _N
        assert len(flags) == _N

    def test_confidence_extracted(self) -> None:
        values, flags = extract_numeric_payload({"confidence": 0.9})
        idx = list(NUMERIC_FIELDS).index("confidence")
        assert values[idx] == pytest.approx(0.9)
        assert flags[idx] == 0.0

    def test_risk_score_extracted(self) -> None:
        values, flags = extract_numeric_payload({"risk_score": 0.5})
        idx = list(NUMERIC_FIELDS).index("risk_score")
        assert values[idx] == pytest.approx(0.5)

    def test_missing_field_value_zero_flag_one(self) -> None:
        values, flags = extract_numeric_payload({"confidence": 0.7})  # others missing
        for field in NUMERIC_FIELDS:
            i = list(NUMERIC_FIELDS).index(field)
            if field == "confidence":
                assert flags[i] == 0.0
            else:
                assert values[i] == 0.0
                assert flags[i] == 1.0

    def test_int_value_cast_to_float(self) -> None:
        values, _ = extract_numeric_payload({"cost": 100})
        idx = list(NUMERIC_FIELDS).index("cost")
        assert isinstance(values[idx], float)
        assert values[idx] == pytest.approx(100.0)

    def test_bool_not_treated_as_numeric(self) -> None:
        values, flags = extract_numeric_payload({"confidence": True})
        idx = list(NUMERIC_FIELDS).index("confidence")
        assert flags[idx] == 1.0  # True is bool, not numeric
        assert values[idx] == 0.0

    def test_string_not_treated_as_numeric(self) -> None:
        values, flags = extract_numeric_payload({"confidence": "high"})
        idx = list(NUMERIC_FIELDS).index("confidence")
        assert flags[idx] == 1.0

    def test_none_not_treated_as_numeric(self) -> None:
        values, flags = extract_numeric_payload({"duration_sec": None})
        idx = list(NUMERIC_FIELDS).index("duration_sec")
        assert flags[idx] == 1.0


class TestExtractNumericFeatures:
    def test_extracts_all_numeric(self) -> None:
        result = extract_numeric_features({"a": 1.0, "b": 2, "c": "skip"})
        assert "a" in result and "b" in result and "c" not in result

    def test_excludes_bool(self) -> None:
        result = extract_numeric_features({"flag": True})
        assert "flag" not in result


# ---------------------------------------------------------------------------
# FeatureEncoder – dimensions
# ---------------------------------------------------------------------------

class TestFeatureEncoderDimensions:
    def test_node_feature_dim_default(self) -> None:
        enc = FeatureEncoder()
        # 3 base + N values + N flags + 0 text = 3 + 2N
        assert enc.node_feature_dim == 3 + _N * 2

    def test_edge_feature_dim(self) -> None:
        assert FeatureEncoder().edge_feature_dim == 3

    def test_node_feature_dim_with_text(self) -> None:
        enc = FeatureEncoder(text_encoder=ZeroTextEncoder(output_dim=8))
        assert enc.node_feature_dim == 3 + _N * 2 + 8

    def test_feature_schema_version(self) -> None:
        assert FeatureEncoder().feature_schema_version == FEATURE_SCHEMA_VERSION

    def test_feature_schema_version_constant(self) -> None:
        assert FEATURE_SCHEMA_VERSION == "0.1.0"


# ---------------------------------------------------------------------------
# FeatureEncoder – encode_node
# ---------------------------------------------------------------------------

class TestEncodeNode:
    def setup_method(self) -> None:
        self.enc = FeatureEncoder()

    def test_output_length(self) -> None:
        result = self.enc.encode_node(_node())
        assert len(result) == self.enc.node_feature_dim

    def test_all_floats(self) -> None:
        result = self.enc.encode_node(_node())
        assert all(isinstance(v, float) for v in result)

    def test_node_type_idx_at_index_0(self) -> None:
        result = self.enc.encode_node(_node(node_type="decision"))
        assert result[0] == pytest.approx(float(NODE_TYPE_INDEX["decision"]))

    def test_sequence_no_at_index_1(self) -> None:
        result = self.enc.encode_node(_node(sequence_no=5))
        assert result[1] == pytest.approx(5.0)

    def test_ts_offset_at_index_2(self) -> None:
        result = self.enc.encode_node(_node(), ts_offset_sec=7.5)
        assert result[2] == pytest.approx(7.5)

    def test_ts_offset_default_zero(self) -> None:
        result = self.enc.encode_node(_node())
        assert result[2] == pytest.approx(0.0)

    def test_confidence_in_payload(self) -> None:
        result = self.enc.encode_node(_node(payload={"confidence": 0.95}))
        idx = 3 + list(NUMERIC_FIELDS).index("confidence")
        assert result[idx] == pytest.approx(0.95)

    def test_missing_confidence_value_zero(self) -> None:
        result = self.enc.encode_node(_node(payload={}))
        idx = 3 + list(NUMERIC_FIELDS).index("confidence")
        assert result[idx] == pytest.approx(0.0)

    def test_missing_confidence_flag_one(self) -> None:
        result = self.enc.encode_node(_node(payload={}))
        flag_idx = 3 + _N + list(NUMERIC_FIELDS).index("confidence")
        assert result[flag_idx] == pytest.approx(1.0)

    def test_present_confidence_flag_zero(self) -> None:
        result = self.enc.encode_node(_node(payload={"confidence": 0.8}))
        flag_idx = 3 + _N + list(NUMERIC_FIELDS).index("confidence")
        assert result[flag_idx] == pytest.approx(0.0)

    def test_all_numeric_fields_populated(self) -> None:
        payload = {f: float(i + 1) for i, f in enumerate(NUMERIC_FIELDS)}
        result = self.enc.encode_node(_node(payload=payload))
        for i, field in enumerate(NUMERIC_FIELDS):
            assert result[3 + i] == pytest.approx(float(i + 1))

    def test_text_zeros_appended_at_end(self) -> None:
        enc = FeatureEncoder(text_encoder=ZeroTextEncoder(output_dim=4))
        result = enc.encode_node(_node())
        text_start = 3 + _N * 2
        assert result[text_start:] == [0.0, 0.0, 0.0, 0.0]

    def test_output_length_with_text_encoder(self) -> None:
        enc = FeatureEncoder(text_encoder=ZeroTextEncoder(output_dim=8))
        result = enc.encode_node(_node())
        assert len(result) == enc.node_feature_dim


# ---------------------------------------------------------------------------
# FeatureEncoder – encode_edge
# ---------------------------------------------------------------------------

class TestEncodeEdge:
    def setup_method(self) -> None:
        self.enc = FeatureEncoder()

    def test_output_length(self) -> None:
        result = self.enc.encode_edge(_edge())
        assert len(result) == 3

    def test_all_floats(self) -> None:
        assert all(isinstance(v, float) for v in self.enc.encode_edge(_edge()))

    def test_edge_type_idx_at_index_0(self) -> None:
        result = self.enc.encode_edge(_edge(edge_type="leads_to"))
        assert result[0] == pytest.approx(float(EDGE_TYPE_INDEX["leads_to"]))

    def test_follows_edge_type_idx(self) -> None:
        result = self.enc.encode_edge(_edge(edge_type="follows"))
        assert result[0] == pytest.approx(float(EDGE_TYPE_INDEX["follows"]))

    def test_time_delta_at_index_1(self) -> None:
        result = self.enc.encode_edge(_edge(time_delta_sec=5.5))
        assert result[1] == pytest.approx(5.5)

    def test_none_time_delta_zero(self) -> None:
        result = self.enc.encode_edge(_edge(time_delta_sec=None))
        assert result[1] == pytest.approx(0.0)

    def test_inferred_true_gives_flag_one(self) -> None:
        result = self.enc.encode_edge(_edge(metadata={"inferred": True}))
        assert result[2] == pytest.approx(1.0)

    def test_inferred_false_gives_flag_zero(self) -> None:
        result = self.enc.encode_edge(_edge(metadata={"inferred": False}))
        assert result[2] == pytest.approx(0.0)

    def test_inferred_absent_gives_flag_zero(self) -> None:
        result = self.enc.encode_edge(_edge(metadata={}))
        assert result[2] == pytest.approx(0.0)

    def test_all_edge_types_have_valid_idx(self) -> None:
        from dtgnn_core.schema.enums import EdgeType
        for et in EdgeType:
            e = _edge(edge_type=str(et))
            result = self.enc.encode_edge(e)
            assert result[0] == pytest.approx(float(EDGE_TYPE_INDEX[str(et)]))


# ---------------------------------------------------------------------------
# FeatureEncoder – encode_trace
# ---------------------------------------------------------------------------

class TestEncodeTrace:
    def setup_method(self) -> None:
        self.enc = FeatureEncoder()

    def test_returns_feature_schema_version(self) -> None:
        ct = _trace(_node())
        result = self.enc.encode_trace(ct)
        assert result["feature_schema_version"] == FEATURE_SCHEMA_VERSION

    def test_node_features_count(self) -> None:
        ct = _trace(_node(node_id="e1", sequence_no=1), _node(node_id="e2", sequence_no=2))
        result = self.enc.encode_trace(ct)
        assert len(result["node_features"]) == 2

    def test_edge_features_count(self) -> None:
        ct = _trace(
            _node(node_id="e1", sequence_no=1),
            _node(node_id="e2", sequence_no=2),
            edges=[_edge()],
        )
        result = self.enc.encode_trace(ct)
        assert len(result["edge_features"]) == 1

    def test_node_feature_dim_reported(self) -> None:
        result = self.enc.encode_trace(_trace(_node()))
        assert result["node_feature_dim"] == self.enc.node_feature_dim

    def test_edge_feature_dim_reported(self) -> None:
        result = self.enc.encode_trace(_trace(_node()))
        assert result["edge_feature_dim"] == self.enc.edge_feature_dim

    def test_ts_offset_of_first_node_is_zero(self) -> None:
        ct = _trace(_node(timestamp="2026-04-20T09:00:00Z"))
        result = self.enc.encode_trace(ct)
        assert result["node_features"][0][2] == pytest.approx(0.0)

    def test_ts_offset_of_second_node(self) -> None:
        ct = _trace(
            _node(node_id="e1", sequence_no=1, timestamp="2026-04-20T09:00:00Z"),
            _node(node_id="e2", sequence_no=2, timestamp="2026-04-20T09:00:10Z"),
        )
        result = self.enc.encode_trace(ct)
        assert result["node_features"][1][2] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# PyGAdapter + FeatureEncoder integration
# ---------------------------------------------------------------------------

class TestPyGAdapterWithEncoder:
    @pytest.fixture(autouse=True)
    def _import_torch(self) -> None:
        pytest.importorskip("torch")
        pytest.importorskip("torch_geometric")

    def _two_node_trace(self) -> CanonicalTrace:
        return _trace(
            _node(node_id="e1", sequence_no=1, timestamp="2026-04-20T09:00:00Z"),
            _node(node_id="e2", sequence_no=2, timestamp="2026-04-20T09:00:05Z",
                  node_type="signal"),
            edges=[_edge(time_delta_sec=5.0, metadata={"inferred": True})],
        )

    def test_x_shape_uses_encoder_dim(self) -> None:
        import torch
        from dtgnn_core.graph.pyg_adapter import PyGAdapter
        enc = FeatureEncoder()
        data = PyGAdapter(encoder=enc).to_data(self._two_node_trace())
        assert data.x.shape == (2, enc.node_feature_dim)

    def test_edge_attr_shape_uses_encoder_dim(self) -> None:
        from dtgnn_core.graph.pyg_adapter import PyGAdapter
        enc = FeatureEncoder()
        data = PyGAdapter(encoder=enc).to_data(self._two_node_trace())
        assert data.edge_attr.shape == (1, enc.edge_feature_dim)

    def test_edge_attr_inferred_flag(self) -> None:
        from dtgnn_core.graph.pyg_adapter import PyGAdapter
        enc = FeatureEncoder()
        data = PyGAdapter(encoder=enc).to_data(self._two_node_trace())
        # edge_attr[:, 2] is inferred_flag
        assert data.edge_attr[0, 2].item() == pytest.approx(1.0)

    def test_edge_attr_time_delta(self) -> None:
        from dtgnn_core.graph.pyg_adapter import PyGAdapter
        enc = FeatureEncoder()
        data = PyGAdapter(encoder=enc).to_data(self._two_node_trace())
        assert data.edge_attr[0, 1].item() == pytest.approx(5.0)

    def test_trace_id_preserved(self) -> None:
        from dtgnn_core.graph.pyg_adapter import PyGAdapter
        enc = FeatureEncoder()
        ct = CanonicalTrace(trace_id="my-id", nodes=[
            _node(node_id="e1", sequence_no=1)
        ], edges=[])
        data = PyGAdapter(encoder=enc).to_data(ct)
        assert data.trace_id == "my-id"

    def test_no_encoder_uses_placeholder_dim(self) -> None:
        from dtgnn_core.graph.pyg_adapter import NODE_FEATURE_DIM, PyGAdapter
        data = PyGAdapter().to_data(self._two_node_trace())
        assert data.x.shape == (2, NODE_FEATURE_DIM)

    def test_no_encoder_edge_attr_placeholder_dim(self) -> None:
        from dtgnn_core.graph.pyg_adapter import EDGE_FEATURE_DIM, PyGAdapter
        data = PyGAdapter().to_data(self._two_node_trace())
        assert data.edge_attr.shape == (1, EDGE_FEATURE_DIM)

    def test_with_text_encoder(self) -> None:
        from dtgnn_core.graph.pyg_adapter import PyGAdapter
        enc = FeatureEncoder(text_encoder=ZeroTextEncoder(output_dim=4))
        data = PyGAdapter(encoder=enc).to_data(self._two_node_trace())
        assert data.x.shape == (2, enc.node_feature_dim)

    def test_full_pipeline_with_encoder(self) -> None:
        from dtgnn_core.graph.builder import TraceGraphBuilder
        from dtgnn_core.graph.pyg_adapter import PyGAdapter
        from dtgnn_core.ingest.normalizer import TraceNormalizer

        raw = {
            "trace_id": "full",
            "events": [
                {"event_id": "e1", "sequence_no": 1, "type": "event",
                 "timestamp": "2026-04-20T09:00:00Z",
                 "payload": {"confidence": 0.9}},
                {"event_id": "e2", "sequence_no": 2, "type": "signal",
                 "timestamp": "2026-04-20T09:00:03Z", "payload": {}},
            ],
        }
        ct = TraceNormalizer().normalize(raw)
        ct = TraceGraphBuilder(mode="lenient").build(ct)
        enc = FeatureEncoder()
        data = PyGAdapter(encoder=enc).to_data(ct)

        assert data.num_nodes == 2
        assert data.x.shape == (2, enc.node_feature_dim)
        assert data.edge_index.shape[0] == 2
        assert data.edge_attr.shape[1] == enc.edge_feature_dim
        # confidence=0.9 should appear in node 0's feature vector
        conf_idx = 3 + list(NUMERIC_FIELDS).index("confidence")
        assert data.x[0, conf_idx].item() == pytest.approx(0.9)
