"""Unit tests for PyGAdapter (graph/pyg_adapter.py)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
_ = pytest.importorskip("torch_geometric")

from torch_geometric.data import Batch, Data  # noqa: E402 (after importorskip)

from dtgnn_core.graph.pyg_adapter import (  # noqa: E402
    EDGE_FEATURE_DIM,
    EDGE_TYPE_INDEX,
    NODE_FEATURE_DIM,
    NODE_TYPE_INDEX,
    NUM_EDGE_TYPES,
    NUM_NODE_TYPES,
    PyGAdapter,
)
from dtgnn_core.schema.canonical_schema import CanonicalEdge, CanonicalNode, CanonicalTrace


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _node(
    node_id: str,
    node_type: str,
    seq: int,
    ts: str = "2026-04-20T09:00:00Z",
) -> CanonicalNode:
    return CanonicalNode(node_id=node_id, node_type=node_type, sequence_no=seq, timestamp=ts)


def _edge(
    src: str,
    dst: str,
    edge_type: str,
    delta: float | None = None,
) -> CanonicalEdge:
    return CanonicalEdge(
        edge_id=f"{src}->{dst}:{edge_type}",
        source=src,
        target=dst,
        edge_type=edge_type,
        time_delta_sec=delta,
        metadata={"inferred": True},
    )


def _trace(
    *nodes: CanonicalNode,
    edges: list[CanonicalEdge] | None = None,
    trace_id: str = "t1",
) -> CanonicalTrace:
    return CanonicalTrace(trace_id=trace_id, nodes=list(nodes), edges=edges or [])


_adapter = PyGAdapter()


# ---------------------------------------------------------------------------
# edge_index
# ---------------------------------------------------------------------------

class TestEdgeIndex:
    def test_shape_is_2_by_num_edges(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows", 1.0), _edge("e1", "e2", "interpreted_as", 1.0)],
        )
        data = _adapter.to_data(ct)
        assert data.edge_index.shape == (2, 2)

    def test_no_edges_gives_empty_shape(self) -> None:
        ct = _trace(_node("e1", "event", 1))
        data = _adapter.to_data(ct)
        assert data.edge_index.shape == (2, 0)

    def test_dtype_is_long(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "event", 2),
            edges=[_edge("e1", "e2", "follows")],
        )
        data = _adapter.to_data(ct)
        assert data.edge_index.dtype == torch.long

    def test_indices_in_valid_range(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
            edges=[_edge("e1", "e2", "follows"), _edge("e2", "e3", "follows")],
        )
        data = _adapter.to_data(ct)
        assert int(data.edge_index.max()) < data.num_nodes

    def test_source_and_target_indices_correct(self) -> None:
        # e1 (idx 0) → e2 (idx 1)
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows")],
        )
        data = _adapter.to_data(ct)
        assert data.edge_index[0, 0].item() == 0
        assert data.edge_index[1, 0].item() == 1

    def test_dangling_edge_is_skipped(self) -> None:
        # ghost-node is not in nodes → its edge should be silently dropped
        ct = _trace(
            _node("e1", "event", 1),
            edges=[_edge("e1", "ghost", "follows"), _edge("ghost", "e1", "follows")],
        )
        data = _adapter.to_data(ct)
        assert data.edge_index.shape == (2, 0)


# ---------------------------------------------------------------------------
# Node features (x)
# ---------------------------------------------------------------------------

class TestNodeFeatures:
    def test_x_shape(self) -> None:
        ct = _trace(_node("e1", "event", 1), _node("e2", "signal", 2))
        data = _adapter.to_data(ct)
        assert data.x.shape == (2, NODE_FEATURE_DIM)

    def test_x_dtype_is_float(self) -> None:
        ct = _trace(_node("e1", "event", 1))
        data = _adapter.to_data(ct)
        assert data.x.dtype == torch.float

    def test_num_nodes_matches_x_rows(self) -> None:
        ct = _trace(_node("e1", "event", 1), _node("e2", "signal", 2), _node("e3", "decision", 3))
        data = _adapter.to_data(ct)
        assert data.num_nodes == 3
        assert data.x.shape[0] == 3

    def test_node_type_idx_in_x(self) -> None:
        ct = _trace(_node("e1", "decision", 1))
        data = _adapter.to_data(ct)
        expected = float(NODE_TYPE_INDEX["decision"])
        assert data.x[0, 0].item() == pytest.approx(expected)

    def test_sequence_no_in_x(self) -> None:
        ct = _trace(_node("e1", "event", 7))
        data = _adapter.to_data(ct)
        assert data.x[0, 1].item() == pytest.approx(7.0)

    def test_first_node_ts_offset_is_zero(self) -> None:
        ct = _trace(_node("e1", "event", 1, "2026-04-20T09:00:00Z"))
        data = _adapter.to_data(ct)
        assert data.x[0, 2].item() == pytest.approx(0.0)

    def test_second_node_ts_offset_is_delta_seconds(self) -> None:
        ct = _trace(
            _node("e1", "event", 1, "2026-04-20T09:00:00Z"),
            _node("e2", "signal", 2, "2026-04-20T09:00:10Z"),
        )
        data = _adapter.to_data(ct)
        assert data.x[1, 2].item() == pytest.approx(10.0)

    def test_empty_trace_gives_zero_rows(self) -> None:
        ct = CanonicalTrace(trace_id="empty", nodes=[], edges=[])
        data = _adapter.to_data(ct)
        assert data.x.shape == (0, NODE_FEATURE_DIM)


# ---------------------------------------------------------------------------
# Edge features (edge_attr)
# ---------------------------------------------------------------------------

class TestEdgeFeatures:
    def test_edge_attr_shape(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows", 5.0), _edge("e1", "e2", "interpreted_as", 5.0)],
        )
        data = _adapter.to_data(ct)
        assert data.edge_attr.shape == (2, EDGE_FEATURE_DIM)

    def test_edge_attr_dtype_is_float(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows")],
        )
        data = _adapter.to_data(ct)
        assert data.edge_attr.dtype == torch.float

    def test_edge_type_idx_correct(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "interpreted_as")],
        )
        data = _adapter.to_data(ct)
        expected = float(EDGE_TYPE_INDEX["interpreted_as"])
        assert data.edge_attr[0, 0].item() == pytest.approx(expected)

    def test_time_delta_stored_in_edge_attr(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows", 3.5)],
        )
        data = _adapter.to_data(ct)
        assert data.edge_attr[0, 1].item() == pytest.approx(3.5)

    def test_none_time_delta_becomes_zero(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows", None)],
        )
        data = _adapter.to_data(ct)
        assert data.edge_attr[0, 1].item() == pytest.approx(0.0)

    def test_no_edges_gives_empty_edge_attr(self) -> None:
        ct = _trace(_node("e1", "event", 1))
        data = _adapter.to_data(ct)
        assert data.edge_attr.shape == (0, EDGE_FEATURE_DIM)

    def test_edge_index_and_edge_attr_row_count_match(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows", 1.0), _edge("e1", "e2", "interpreted_as", 1.0)],
        )
        data = _adapter.to_data(ct)
        assert data.edge_index.shape[1] == data.edge_attr.shape[0]


# ---------------------------------------------------------------------------
# Custom Data attributes
# ---------------------------------------------------------------------------

class TestCustomAttributes:
    def test_trace_id_preserved(self) -> None:
        ct = _trace(_node("e1", "event", 1), trace_id="abc-xyz-789")
        data = _adapter.to_data(ct)
        assert data.trace_id == "abc-xyz-789"

    def test_node_type_list_values(self) -> None:
        ct = _trace(_node("e1", "event", 1), _node("e2", "decision", 2))
        data = _adapter.to_data(ct)
        assert data.node_type == ["event", "decision"]

    def test_node_type_list_length(self) -> None:
        ct = _trace(_node("e1", "event", 1), _node("e2", "signal", 2), _node("e3", "decision", 3))
        data = _adapter.to_data(ct)
        assert len(data.node_type) == 3

    def test_edge_type_list_values(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows"), _edge("e1", "e2", "interpreted_as")],
        )
        data = _adapter.to_data(ct)
        assert set(data.edge_type) == {"follows", "interpreted_as"}

    def test_edge_type_list_length_matches_edges(self) -> None:
        ct = _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            edges=[_edge("e1", "e2", "follows"), _edge("e1", "e2", "interpreted_as")],
        )
        data = _adapter.to_data(ct)
        assert len(data.edge_type) == data.edge_index.shape[1]

    def test_y_is_none_by_default(self) -> None:
        ct = _trace(_node("e1", "event", 1))
        data = _adapter.to_data(ct)
        assert data.y is None

    def test_y_classification_label(self) -> None:
        ct = _trace(_node("e1", "event", 1))
        data = _adapter.to_data(ct, y=torch.tensor([1]))
        assert data.y.item() == 1

    def test_y_regression_label(self) -> None:
        ct = _trace(_node("e1", "event", 1))
        data = _adapter.to_data(ct, y=torch.tensor([0.82]))
        assert data.y.item() == pytest.approx(0.82)

    def test_y_multi_class_tensor(self) -> None:
        ct = _trace(_node("e1", "event", 1))
        y = torch.tensor([0, 1, 0])
        data = _adapter.to_data(ct, y=y)
        assert data.y.shape == (3,)


# ---------------------------------------------------------------------------
# to_data_list
# ---------------------------------------------------------------------------

class TestToDataList:
    def test_returns_correct_number_of_data(self) -> None:
        traces = [
            _trace(_node("e1", "event", 1), trace_id="t1"),
            _trace(_node("e2", "signal", 1), trace_id="t2"),
            _trace(_node("e3", "decision", 1), trace_id="t3"),
        ]
        result = _adapter.to_data_list(traces)
        assert len(result) == 3

    def test_all_items_are_data_instances(self) -> None:
        traces = [_trace(_node("e1", "event", 1)), _trace(_node("e2", "event", 1))]
        result = _adapter.to_data_list(traces)
        assert all(isinstance(d, Data) for d in result)

    def test_trace_ids_are_distinct(self) -> None:
        traces = [
            _trace(_node("e1", "event", 1), trace_id="trace-A"),
            _trace(_node("e2", "event", 1), trace_id="trace-B"),
        ]
        result = _adapter.to_data_list(traces)
        assert result[0].trace_id == "trace-A"
        assert result[1].trace_id == "trace-B"

    def test_with_labels(self) -> None:
        traces = [
            _trace(_node("e1", "event", 1), trace_id="t1"),
            _trace(_node("e2", "event", 1), trace_id="t2"),
        ]
        ys = [torch.tensor([0]), torch.tensor([1])]
        result = _adapter.to_data_list(traces, ys=ys)
        assert result[0].y.item() == 0
        assert result[1].y.item() == 1

    def test_adapter_reusable_across_calls(self) -> None:
        a = PyGAdapter()
        ct = _trace(_node("e1", "event", 1))
        d1 = a.to_data(ct)
        d2 = a.to_data(ct)
        assert d1.trace_id == d2.trace_id
        assert d1.x.shape == d2.x.shape


# ---------------------------------------------------------------------------
# PyG Batch compatibility
# ---------------------------------------------------------------------------

class TestBatchCompatibility:
    def test_batch_from_data_list(self) -> None:
        traces = [
            _trace(
                _node("e1", "event", 1),
                _node("e2", "signal", 2),
                edges=[_edge("e1", "e2", "follows", 1.0)],
                trace_id="t1",
            ),
            _trace(_node("e3", "decision", 1), trace_id="t2"),
        ]
        data_list = _adapter.to_data_list(traces)
        batch = Batch.from_data_list(data_list)
        assert batch.num_nodes == 3
        assert batch.num_edges == 1

    def test_batch_x_shape(self) -> None:
        traces = [
            _trace(_node("e1", "event", 1), _node("e2", "signal", 2), trace_id="t1"),
            _trace(_node("e3", "decision", 1), trace_id="t2"),
        ]
        batch = Batch.from_data_list(_adapter.to_data_list(traces))
        assert batch.x.shape == (3, NODE_FEATURE_DIM)

    def test_batch_edge_index_shift(self) -> None:
        # Two graphs each with 2 nodes → batch has 4 nodes
        # Edge in graph 2 should be shifted by 2
        traces = [
            _trace(
                _node("a1", "event", 1), _node("a2", "signal", 2),
                edges=[_edge("a1", "a2", "follows")], trace_id="t1",
            ),
            _trace(
                _node("b1", "event", 1), _node("b2", "decision", 2),
                edges=[_edge("b1", "b2", "follows")], trace_id="t2",
            ),
        ]
        batch = Batch.from_data_list(_adapter.to_data_list(traces))
        assert batch.num_nodes == 4
        assert batch.num_edges == 2


# ---------------------------------------------------------------------------
# Index mapping constants
# ---------------------------------------------------------------------------

class TestIndexMappings:
    def test_all_event_types_have_node_type_index(self) -> None:
        from dtgnn_core.schema.enums import EventType
        for et in EventType:
            assert str(et) in NODE_TYPE_INDEX, f"EventType.{et} missing from NODE_TYPE_INDEX"

    def test_all_edge_types_have_edge_type_index(self) -> None:
        from dtgnn_core.schema.enums import EdgeType
        for et in EdgeType:
            assert str(et) in EDGE_TYPE_INDEX, f"EdgeType.{et} missing from EDGE_TYPE_INDEX"

    def test_node_type_indices_are_unique(self) -> None:
        vals = list(NODE_TYPE_INDEX.values())
        assert len(vals) == len(set(vals))

    def test_edge_type_indices_are_unique(self) -> None:
        vals = list(EDGE_TYPE_INDEX.values())
        assert len(vals) == len(set(vals))

    def test_num_node_types_constant(self) -> None:
        assert NUM_NODE_TYPES == len(NODE_TYPE_INDEX)

    def test_num_edge_types_constant(self) -> None:
        assert NUM_EDGE_TYPES == len(EDGE_TYPE_INDEX)


# ---------------------------------------------------------------------------
# Full pipeline integration
# ---------------------------------------------------------------------------

class TestFullPipelineIntegration:
    """raw dict → normalizer → builder → PyGAdapter."""

    def _build_trace(self) -> CanonicalTrace:
        from dtgnn_core.graph.builder import TraceGraphBuilder
        from dtgnn_core.ingest.normalizer import TraceNormalizer

        raw = {
            "trace_id": "pipeline-test",
            "events": [
                {
                    "event_id": "e1", "sequence_no": 1, "type": "event",
                    "timestamp": "2026-04-20T09:00:00Z", "payload": {},
                },
                {
                    "event_id": "e2", "sequence_no": 2, "type": "signal",
                    "timestamp": "2026-04-20T09:00:03Z", "payload": {},
                },
                {
                    "event_id": "e3", "sequence_no": 3, "type": "decision",
                    "timestamp": "2026-04-20T09:00:07Z", "payload": {},
                },
            ],
        }
        ct = TraceNormalizer().normalize(raw)
        return TraceGraphBuilder(mode="lenient").build(ct)

    def test_pipeline_num_nodes(self) -> None:
        data = _adapter.to_data(self._build_trace())
        assert data.num_nodes == 3

    def test_pipeline_has_edges(self) -> None:
        data = _adapter.to_data(self._build_trace())
        assert data.edge_index.shape[1] > 0

    def test_pipeline_trace_id(self) -> None:
        data = _adapter.to_data(self._build_trace())
        assert data.trace_id == "pipeline-test"

    def test_pipeline_x_shape(self) -> None:
        data = _adapter.to_data(self._build_trace())
        assert data.x.shape == (3, NODE_FEATURE_DIM)

    def test_pipeline_time_deltas_nonzero(self) -> None:
        # ts offsets differ → time_delta_sec should be > 0
        data = _adapter.to_data(self._build_trace())
        follows = data.edge_attr[data.edge_attr[:, 0] == float(EDGE_TYPE_INDEX["follows"])]
        assert follows[:, 1].sum().item() > 0
