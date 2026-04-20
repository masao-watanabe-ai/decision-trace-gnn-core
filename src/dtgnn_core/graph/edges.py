"""Edge construction helpers for TraceGraphBuilder."""
from __future__ import annotations

from datetime import datetime

from dtgnn_core.schema.canonical_schema import CanonicalEdge, CanonicalNode

# (src_node_type, dst_node_type) -> edge_type
SEMANTIC_EDGE_RULES: dict[tuple[str, str], str] = {
    ("event",    "signal"):   "interpreted_as",
    ("signal",   "decision"): "leads_to",
    ("decision", "boundary"): "constrained_by",
    ("decision", "human"):    "reviewed_by",
    ("decision", "action"):   "executed_as",
    ("action",   "outcome"):  "results_in",
    ("context",  "signal"):   "context_for",
    ("context",  "decision"): "context_for",
}


def compute_time_delta(src_ts: str, dst_ts: str) -> float | None:
    """Seconds from src to dst; None if either timestamp is unparseable."""
    try:
        return (
            datetime.fromisoformat(dst_ts) - datetime.fromisoformat(src_ts)
        ).total_seconds()
    except (ValueError, TypeError):
        return None


def make_follows_edge(src: CanonicalNode, dst: CanonicalNode) -> CanonicalEdge:
    return CanonicalEdge(
        edge_id=f"{src.node_id}->{dst.node_id}:follows",
        source=src.node_id,
        target=dst.node_id,
        edge_type="follows",
        time_delta_sec=compute_time_delta(src.timestamp, dst.timestamp),
        metadata={"inferred": True},
    )


def make_semantic_edge(
    src: CanonicalNode, dst: CanonicalNode, edge_type: str
) -> CanonicalEdge:
    return CanonicalEdge(
        edge_id=f"{src.node_id}->{dst.node_id}:{edge_type}",
        source=src.node_id,
        target=dst.node_id,
        edge_type=edge_type,
        time_delta_sec=compute_time_delta(src.timestamp, dst.timestamp),
        metadata={"inferred": True},
    )
