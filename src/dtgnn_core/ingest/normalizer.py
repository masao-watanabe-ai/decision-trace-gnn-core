from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from dtgnn_core.ingest.validator import TraceValidator
from dtgnn_core.schema.canonical_schema import CanonicalEdge, CanonicalNode, CanonicalTrace
from dtgnn_core.schema.trace_schema import TraceEvent, TraceRecord


class TraceNormalizer:
    """Convert a raw trace dict (or TraceRecord) into a CanonicalTrace.

    Responsibilities:
    - Run structural validation via TraceValidator.
    - Sort events by sequence_no.
    - Normalize timestamps to UTC ISO 8601 (Z-suffix).
    - Build CanonicalNode list; edges are left empty for the graph builder.
    """

    def __init__(self, strict: bool = True) -> None:
        self.strict = strict
        self._validator = TraceValidator(strict=strict)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def normalize(self, raw: dict[str, Any] | TraceRecord) -> CanonicalTrace:
        trace = self._to_record(raw)
        ordered = sorted(trace.events, key=lambda e: e.sequence_no)
        nodes = [_make_node(e) for e in ordered]
        return CanonicalTrace(
            trace_id=trace.trace_id,
            domain=trace.domain,
            nodes=nodes,
            edges=[],  # populated by graph builder in a later step
            labels=trace.labels,
            metadata=trace.trace_metadata,
        )

    def fit_transform(self, raw: dict[str, Any] | TraceRecord) -> CanonicalTrace:
        """Alias for normalize(); kept for API compatibility."""
        return self.normalize(raw)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_record(self, raw: dict[str, Any] | TraceRecord) -> TraceRecord:
        if isinstance(raw, TraceRecord):
            return raw
        return self._validator.validate(raw)


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _normalize_timestamp(ts: str) -> str:
    """Convert any tz-aware ISO 8601 string to UTC with Z suffix."""
    dt = datetime.fromisoformat(ts)
    utc = dt.astimezone(timezone.utc)
    return utc.isoformat().replace("+00:00", "Z")


def _make_node(e: TraceEvent) -> CanonicalNode:
    return CanonicalNode(
        node_id=e.event_id,
        node_type=e.type,
        sequence_no=e.sequence_no,
        timestamp=_normalize_timestamp(e.timestamp),
        actor=e.actor,
        payload=e.payload,
        labels=e.labels,
        metadata={
            "parent_event_id": e.parent_event_id,
            "related_ids": e.related_ids,
            "tags": e.tags,
        },
    )
