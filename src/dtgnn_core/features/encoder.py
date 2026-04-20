"""FeatureEncoder: assembles node and edge feature vectors."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from dtgnn_core.features.numeric import NUMERIC_FIELDS, extract_numeric_payload
from dtgnn_core.features.text import TextEncoder, ZeroTextEncoder
from dtgnn_core.schema.canonical_schema import CanonicalEdge, CanonicalNode, CanonicalTrace
from dtgnn_core.schema.enums import EDGE_TYPE_INDEX, NODE_TYPE_INDEX, NUM_EDGE_TYPES, NUM_NODE_TYPES

FEATURE_SCHEMA_VERSION: str = "0.1.0"

_N_NUMERIC: int = len(NUMERIC_FIELDS)


class FeatureEncoder:
    """Encode CanonicalNode / CanonicalEdge into stable flat float vectors.

    Node feature layout  (indices are stable across versions)
    ----------------------------------------------------------
    [0]            node_type_idx
    [1]            sequence_no
    [2]            timestamp_offset_sec  (from first node in trace)
    [3 … 3+N)      numeric payload values   N = len(NUMERIC_FIELDS)
    [3+N … 3+2N)   numeric missing flags    1.0 = absent, 0.0 = present
    [3+2N …]       text embedding           text_encoder.output_dim dims

    Edge feature layout
    -------------------
    [0]  edge_type_idx
    [1]  time_delta_sec    (0.0 when absent)
    [2]  inferred_flag     (1.0 if metadata["inferred"] is True)
    """

    feature_schema_version: str = FEATURE_SCHEMA_VERSION

    def __init__(self, text_encoder: TextEncoder | None = None) -> None:
        self._text_encoder: TextEncoder = (
            text_encoder if text_encoder is not None else ZeroTextEncoder(output_dim=0)
        )

    # ------------------------------------------------------------------
    # Dimension properties
    # ------------------------------------------------------------------

    @property
    def node_feature_dim(self) -> int:
        """Total width of a node feature vector."""
        return 3 + _N_NUMERIC * 2 + self._text_encoder.output_dim

    @property
    def edge_feature_dim(self) -> int:
        """Total width of an edge feature vector."""
        return 3

    # ------------------------------------------------------------------
    # Per-object encoding
    # ------------------------------------------------------------------

    def encode_node(
        self,
        node: CanonicalNode,
        *,
        ts_offset_sec: float = 0.0,
    ) -> list[float]:
        """Return a float vector of length *node_feature_dim*."""
        type_idx = float(NODE_TYPE_INDEX.get(node.node_type, NUM_NODE_TYPES))
        num_values, num_flags = extract_numeric_payload(node.payload)
        content = str(node.payload.get("content") or "")
        text_vec = self._text_encoder.encode(content)
        return [type_idx, float(node.sequence_no), ts_offset_sec,
                *num_values, *num_flags, *text_vec]

    def encode_edge(self, edge: CanonicalEdge) -> list[float]:
        """Return a float vector of length *edge_feature_dim* (== 3)."""
        type_idx = float(EDGE_TYPE_INDEX.get(edge.edge_type, NUM_EDGE_TYPES))
        delta = float(edge.time_delta_sec) if edge.time_delta_sec is not None else 0.0
        inferred = 1.0 if edge.metadata.get("inferred") is True else 0.0
        return [type_idx, delta, inferred]

    # ------------------------------------------------------------------
    # Trace-level encoding
    # ------------------------------------------------------------------

    def encode_trace(self, trace: CanonicalTrace) -> dict[str, Any]:
        """Encode all nodes and edges; return dict ready for downstream use."""
        nodes = trace.nodes
        t0 = _parse_ts(nodes[0].timestamp) if nodes else 0.0

        return {
            "feature_schema_version": self.feature_schema_version,
            "node_feature_dim": self.node_feature_dim,
            "edge_feature_dim": self.edge_feature_dim,
            "node_features": [
                self.encode_node(n, ts_offset_sec=_parse_ts(n.timestamp) - t0)
                for n in nodes
            ],
            "edge_features": [self.encode_edge(e) for e in trace.edges],
        }


# ------------------------------------------------------------------
# Module-level helper
# ------------------------------------------------------------------

def _parse_ts(ts: str) -> float:
    try:
        return datetime.fromisoformat(ts).timestamp()
    except (ValueError, TypeError):
        return 0.0
