"""PyGAdapter: CanonicalTrace → PyTorch Geometric Data."""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

import torch
from torch_geometric.data import Data

from dtgnn_core.schema.canonical_schema import CanonicalTrace

# Index mappings imported from enums so encoder and adapter share one source
from dtgnn_core.schema.enums import (
    EDGE_TYPE_INDEX,
    NODE_TYPE_INDEX,
    NUM_EDGE_TYPES,
    NUM_NODE_TYPES,
)

if TYPE_CHECKING:
    from dtgnn_core.features.encoder import FeatureEncoder

# Re-export for downstream code that imports these names from this module
__all__ = [
    "PyGAdapter",
    "NODE_TYPE_INDEX",
    "EDGE_TYPE_INDEX",
    "NUM_NODE_TYPES",
    "NUM_EDGE_TYPES",
    "NODE_FEATURE_DIM",
    "EDGE_FEATURE_DIM",
]

# Placeholder feature widths (used when no FeatureEncoder is provided)
NODE_FEATURE_DIM: int = 3  # [type_idx, sequence_no, ts_offset_sec]
EDGE_FEATURE_DIM: int = 2  # [type_idx, time_delta_sec]


class PyGAdapter:
    """Convert a graph-ready CanonicalTrace into a PyG Data object.

    Parameters
    ----------
    encoder:
        Optional FeatureEncoder.  When provided, *x* and *edge_attr* are
        built using the encoder's full feature vectors.  When omitted the
        v0.1 placeholder (3-dim node, 2-dim edge) is used and all
        existing tests continue to pass without change.

    Placeholder node features (encoder=None)
    -----------------------------------------
    x[:, 0]  node_type_idx
    x[:, 1]  sequence_no
    x[:, 2]  timestamp_offset_sec from first node

    Placeholder edge features (encoder=None)
    -----------------------------------------
    edge_attr[:, 0]  edge_type_idx
    edge_attr[:, 1]  time_delta_sec  (0.0 when absent)

    Custom Data attributes (both modes)
    ------------------------------------
    trace_id   str
    node_type  list[str]
    edge_type  list[str]
    y          Tensor | None
    """

    def __init__(self, encoder: FeatureEncoder | None = None) -> None:
        self.encoder = encoder

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def to_data(
        self,
        trace: CanonicalTrace,
        y: torch.Tensor | None = None,
    ) -> Data:
        if self.encoder is not None:
            return self._to_data_encoded(trace, y)
        return self._to_data_placeholder(trace, y)

    def to_data_list(
        self,
        traces: list[CanonicalTrace],
        ys: list[torch.Tensor] | None = None,
    ) -> list[Data]:
        if ys is None:
            return [self.to_data(t) for t in traces]
        return [self.to_data(t, y) for t, y in zip(traces, ys)]

    # ------------------------------------------------------------------
    # Convenience: raw dict → normalizer → builder → Data
    # ------------------------------------------------------------------

    @classmethod
    def from_raw(
        cls,
        raw: dict[str, Any],
        mode: str = "semantic_enriched",
        strict: bool = True,
        encoder: FeatureEncoder | None = None,
    ) -> Data:
        """Normalise *raw* trace, build the graph, convert to Data."""
        from dtgnn_core.graph.builder import TraceGraphBuilder
        from dtgnn_core.ingest.normalizer import TraceNormalizer
        ct = TraceNormalizer(strict=strict).normalize(raw)
        ct = TraceGraphBuilder(mode=mode).build(ct)
        return cls(encoder=encoder).to_data(ct)

    # ------------------------------------------------------------------
    # Internal: placeholder path (encoder=None, existing behaviour)
    # ------------------------------------------------------------------

    def _to_data_placeholder(
        self,
        trace: CanonicalTrace,
        y: torch.Tensor | None,
    ) -> Data:
        nodes = trace.nodes
        edges = trace.edges
        num_nodes = len(nodes)

        node_index: dict[str, int] = {n.node_id: i for i, n in enumerate(nodes)}
        t0 = _parse_ts(nodes[0].timestamp) if nodes else 0.0

        x_rows: list[list[float]] = [
            [
                float(NODE_TYPE_INDEX.get(n.node_type, NUM_NODE_TYPES)),
                float(n.sequence_no),
                _parse_ts(n.timestamp) - t0,
            ]
            for n in nodes
        ]
        x = (
            torch.tensor(x_rows, dtype=torch.float)
            if x_rows
            else torch.zeros((0, NODE_FEATURE_DIM), dtype=torch.float)
        )

        valid, edge_index, edge_attr, edge_types = _build_edges_placeholder(
            edges, node_index
        )
        return _assemble(x, edge_index, edge_attr, edge_types, trace, num_nodes, y)

    # ------------------------------------------------------------------
    # Internal: encoder path
    # ------------------------------------------------------------------

    def _to_data_encoded(
        self,
        trace: CanonicalTrace,
        y: torch.Tensor | None,
    ) -> Data:
        enc = self.encoder  # not None here
        nodes = trace.nodes
        edges = trace.edges
        num_nodes = len(nodes)

        node_index: dict[str, int] = {n.node_id: i for i, n in enumerate(nodes)}
        t0 = _parse_ts(nodes[0].timestamp) if nodes else 0.0

        x_rows = [
            enc.encode_node(n, ts_offset_sec=_parse_ts(n.timestamp) - t0)
            for n in nodes
        ]
        x = (
            torch.tensor(x_rows, dtype=torch.float)
            if x_rows
            else torch.zeros((0, enc.node_feature_dim), dtype=torch.float)
        )

        valid_triples = _filter_edges(edges, node_index)
        if valid_triples:
            src_list, dst_list, valid_edges = zip(*valid_triples)
            edge_index = torch.tensor([list(src_list), list(dst_list)], dtype=torch.long)
            edge_attr = torch.tensor(
                [enc.encode_edge(e) for _, _, e in valid_triples], dtype=torch.float
            )
            edge_types = [e.edge_type for _, _, e in valid_triples]
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, enc.edge_feature_dim), dtype=torch.float)
            edge_types = []

        return _assemble(x, edge_index, edge_attr, edge_types, trace, num_nodes, y)


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _filter_edges(
    edges: list[Any],
    node_index: dict[str, int],
) -> list[tuple[int, int, Any]]:
    return [
        (node_index[e.source], node_index[e.target], e)
        for e in edges
        if e.source in node_index and e.target in node_index
    ]


def _build_edges_placeholder(
    edges: list[Any],
    node_index: dict[str, int],
) -> tuple[list[Any], torch.Tensor, torch.Tensor, list[str]]:
    valid = _filter_edges(edges, node_index)
    if valid:
        src_list, dst_list, valid_edges = zip(*valid)
        edge_index = torch.tensor([list(src_list), list(dst_list)], dtype=torch.long)
        edge_attr = torch.tensor(
            [
                [
                    float(EDGE_TYPE_INDEX.get(e.edge_type, NUM_EDGE_TYPES)),
                    float(e.time_delta_sec) if e.time_delta_sec is not None else 0.0,
                ]
                for _, _, e in valid
            ],
            dtype=torch.float,
        )
        edge_types = [e.edge_type for _, _, e in valid]
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float)
        edge_types = []
    return valid, edge_index, edge_attr, edge_types


def _assemble(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    edge_types: list[str],
    trace: CanonicalTrace,
    num_nodes: int,
    y: torch.Tensor | None,
) -> Data:
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=num_nodes)
    data.trace_id = trace.trace_id
    data.node_type = [n.node_type for n in trace.nodes]
    data.edge_type = edge_types
    if y is not None:
        data.y = y
    return data


def _parse_ts(ts: str) -> float:
    """Return POSIX timestamp (float seconds) for an ISO 8601 string; 0.0 on error."""
    try:
        return datetime.fromisoformat(ts).timestamp()
    except (ValueError, TypeError):
        return 0.0
