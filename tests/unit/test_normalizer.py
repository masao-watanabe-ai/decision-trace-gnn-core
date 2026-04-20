"""Unit tests for TraceNormalizer."""
from __future__ import annotations

from typing import Any

import pytest

from dtgnn_core.ingest.normalizer import TraceNormalizer
from dtgnn_core.ingest.validator import TraceValidationError
from dtgnn_core.schema.canonical_schema import CanonicalTrace


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _event(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "event_id": "e1",
        "sequence_no": 1,
        "type": "event",
        "timestamp": "2026-04-20T09:00:00Z",
        "payload": {},
    }
    base.update(overrides)
    return base


def _trace(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "trace_id": "t1",
        "events": [_event()],
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Happy-path: return type and basic shape
# ---------------------------------------------------------------------------

class TestReturnShape:
    def test_returns_canonical_trace(self) -> None:
        ct = TraceNormalizer().normalize(_trace())
        assert isinstance(ct, CanonicalTrace)

    def test_trace_id_preserved(self) -> None:
        ct = TraceNormalizer().normalize(_trace(trace_id="abc-123"))
        assert ct.trace_id == "abc-123"

    def test_single_event_produces_one_node(self) -> None:
        ct = TraceNormalizer().normalize(_trace())
        assert len(ct.nodes) == 1

    def test_edges_are_empty(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1),
            _event(event_id="e2", sequence_no=2, type="decision"),
        ]
        ct = TraceNormalizer().normalize(_trace(events=events))
        assert ct.edges == []

    def test_fit_transform_alias(self) -> None:
        ct = TraceNormalizer().fit_transform(_trace())
        assert isinstance(ct, CanonicalTrace)


# ---------------------------------------------------------------------------
# Node field mapping
# ---------------------------------------------------------------------------

class TestNodeFields:
    def test_node_id_equals_event_id(self) -> None:
        ct = TraceNormalizer().normalize(_trace(events=[_event(event_id="ev-42")]))
        assert ct.nodes[0].node_id == "ev-42"

    def test_node_type_equals_event_type(self) -> None:
        ct = TraceNormalizer().normalize(_trace(events=[_event(type="decision")]))
        assert ct.nodes[0].node_type == "decision"

    def test_sequence_no_preserved(self) -> None:
        ct = TraceNormalizer().normalize(_trace(events=[_event(sequence_no=7)]))
        assert ct.nodes[0].sequence_no == 7

    def test_actor_preserved(self) -> None:
        ct = TraceNormalizer().normalize(_trace(events=[_event(actor="agent-1")]))
        assert ct.nodes[0].actor == "agent-1"

    def test_actor_none_when_absent(self) -> None:
        ct = TraceNormalizer().normalize(_trace())
        assert ct.nodes[0].actor is None

    def test_payload_preserved(self) -> None:
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(payload={"decision_type": "approve"})])
        )
        assert ct.nodes[0].payload == {"decision_type": "approve"}

    def test_labels_preserved_on_node(self) -> None:
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(labels={"priority": "high"})])
        )
        assert ct.nodes[0].labels == {"priority": "high"}

    def test_metadata_contains_parent_event_id(self) -> None:
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(parent_event_id="e0")])
        )
        assert ct.nodes[0].metadata["parent_event_id"] == "e0"

    def test_metadata_contains_related_ids(self) -> None:
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(related_ids=["r1", "r2"])])
        )
        assert ct.nodes[0].metadata["related_ids"] == ["r1", "r2"]

    def test_metadata_contains_tags(self) -> None:
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(tags=["vip", "escalated"])])
        )
        assert ct.nodes[0].metadata["tags"] == ["vip", "escalated"]


# ---------------------------------------------------------------------------
# Sequence ordering
# ---------------------------------------------------------------------------

class TestSequenceOrdering:
    def test_nodes_sorted_by_sequence_no(self) -> None:
        events = [
            _event(event_id="e3", sequence_no=3, type="outcome"),
            _event(event_id="e1", sequence_no=1, type="event"),
            _event(event_id="e2", sequence_no=2, type="decision"),
        ]
        ct = TraceNormalizer().normalize(_trace(events=events))
        assert [n.node_id for n in ct.nodes] == ["e1", "e2", "e3"]
        assert [n.sequence_no for n in ct.nodes] == [1, 2, 3]

    def test_order_is_stable_when_already_sorted(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1),
            _event(event_id="e2", sequence_no=2, type="decision"),
        ]
        ct = TraceNormalizer().normalize(_trace(events=events))
        assert ct.nodes[0].node_id == "e1"
        assert ct.nodes[1].node_id == "e2"


# ---------------------------------------------------------------------------
# Timestamp normalization
# ---------------------------------------------------------------------------

class TestTimestampNormalization:
    def test_utc_z_unchanged(self) -> None:
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(timestamp="2026-04-20T09:00:00Z")])
        )
        assert ct.nodes[0].timestamp == "2026-04-20T09:00:00Z"

    def test_positive_offset_converted_to_utc(self) -> None:
        # +09:00 → subtract 9h
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(timestamp="2026-04-20T18:00:00+09:00")])
        )
        assert ct.nodes[0].timestamp == "2026-04-20T09:00:00Z"

    def test_negative_offset_converted_to_utc(self) -> None:
        # -05:00 → add 5h
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(timestamp="2026-04-20T04:00:00-05:00")])
        )
        assert ct.nodes[0].timestamp == "2026-04-20T09:00:00Z"

    def test_fractional_seconds_preserved(self) -> None:
        ct = TraceNormalizer().normalize(
            _trace(events=[_event(timestamp="2026-04-20T09:00:00.123456Z")])
        )
        assert ct.nodes[0].timestamp == "2026-04-20T09:00:00.123456Z"

    def test_all_nodes_timestamps_are_utc(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1, timestamp="2026-04-20T09:00:00+09:00"),
            _event(event_id="e2", sequence_no=2, timestamp="2026-04-20T10:00:00+09:00"),
        ]
        ct = TraceNormalizer().normalize(_trace(events=events))
        assert ct.nodes[0].timestamp == "2026-04-20T00:00:00Z"
        assert ct.nodes[1].timestamp == "2026-04-20T01:00:00Z"


# ---------------------------------------------------------------------------
# Trace-level fields
# ---------------------------------------------------------------------------

class TestTraceLevelFields:
    def test_domain_preserved(self) -> None:
        ct = TraceNormalizer().normalize(_trace(domain="call_center"))
        assert ct.domain == "call_center"

    def test_domain_none_when_absent(self) -> None:
        ct = TraceNormalizer().normalize(_trace())
        assert ct.domain is None

    def test_labels_preserved(self) -> None:
        ct = TraceNormalizer().normalize(_trace(labels={"env": "prod", "version": "2"}))
        assert ct.labels == {"env": "prod", "version": "2"}

    def test_trace_metadata_preserved(self) -> None:
        ct = TraceNormalizer().normalize(_trace(trace_metadata={"source": "crm"}))
        assert ct.metadata == {"source": "crm"}

    def test_empty_labels_and_metadata_by_default(self) -> None:
        ct = TraceNormalizer().normalize(_trace())
        assert ct.labels == {}
        assert ct.metadata == {}


# ---------------------------------------------------------------------------
# Lenient mode
# ---------------------------------------------------------------------------

class TestLenientMode:
    def test_unknown_type_becomes_context(self) -> None:
        raw = _trace(events=[_event(type="totally_unknown")])
        ct = TraceNormalizer(strict=False).normalize(raw)
        assert ct.nodes[0].node_type == "context"

    def test_multiple_unknown_types_all_become_context(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1, type="foo"),
            _event(event_id="e2", sequence_no=2, type="bar"),
        ]
        ct = TraceNormalizer(strict=False).normalize(_trace(events=events))
        assert all(n.node_type == "context" for n in ct.nodes)

    def test_known_types_unchanged_in_lenient(self) -> None:
        ct = TraceNormalizer(strict=False).normalize(_trace(events=[_event(type="signal")]))
        assert ct.nodes[0].node_type == "signal"


# ---------------------------------------------------------------------------
# Validator error propagation
# ---------------------------------------------------------------------------

class TestValidatorErrorPropagation:
    def test_missing_trace_id_raises(self) -> None:
        with pytest.raises(TraceValidationError, match="trace_id"):
            TraceNormalizer().normalize({"events": [_event()]})

    def test_empty_events_raises(self) -> None:
        with pytest.raises(TraceValidationError, match="events"):
            TraceNormalizer().normalize(_trace(events=[]))

    def test_invalid_timestamp_raises(self) -> None:
        with pytest.raises(TraceValidationError, match="timestamp"):
            TraceNormalizer().normalize(_trace(events=[_event(timestamp="2026-04-20")]))

    def test_duplicate_event_id_raises(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1),
            _event(event_id="e1", sequence_no=2),
        ]
        with pytest.raises(TraceValidationError, match="event_id"):
            TraceNormalizer().normalize(_trace(events=events))

    def test_unknown_type_strict_raises(self) -> None:
        with pytest.raises(TraceValidationError, match="event type"):
            TraceNormalizer(strict=True).normalize(_trace(events=[_event(type="???")]))

    def test_non_dict_payload_raises(self) -> None:
        with pytest.raises(TraceValidationError, match="payload"):
            TraceNormalizer().normalize(_trace(events=[_event(payload="bad")]))

    def test_accepts_trace_record_directly(self) -> None:
        from dtgnn_core.schema.trace_schema import TraceRecord
        record = TraceRecord.model_validate(_trace())
        ct = TraceNormalizer().normalize(record)
        assert ct.trace_id == "t1"
