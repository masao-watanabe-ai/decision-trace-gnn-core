"""Unit tests for TraceValidator (strict and lenient modes)."""
from __future__ import annotations

from typing import Any

import pytest

from dtgnn_core.ingest.validator import TraceValidationError, TraceValidator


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
# Normal (happy-path) cases
# ---------------------------------------------------------------------------

class TestHappyPath:
    def test_accepts_minimal_trace(self) -> None:
        trace = TraceValidator().validate(_trace())
        assert trace.trace_id == "t1"
        assert len(trace.events) == 1

    def test_returns_trace_record_with_correct_fields(self) -> None:
        trace = TraceValidator().validate(_trace())
        ev = trace.events[0]
        assert ev.event_id == "e1"
        assert ev.sequence_no == 1
        assert ev.type == "event"

    def test_accepts_all_valid_event_types(self) -> None:
        types = ["event", "signal", "decision", "boundary", "human", "action", "outcome", "context"]
        for i, et in enumerate(types):
            raw = _trace(events=[_event(event_id=f"e{i}", sequence_no=i + 1, type=et)])
            trace = TraceValidator().validate(raw)
            assert trace.events[0].type == et

    def test_accepts_multi_event_trace(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1, type="event"),
            _event(event_id="e2", sequence_no=2, type="decision"),
            _event(event_id="e3", sequence_no=3, type="outcome"),
        ]
        trace = TraceValidator().validate(_trace(events=events))
        assert len(trace.events) == 3

    def test_accepts_optional_fields(self) -> None:
        raw = _trace(
            domain="call_center",
            trace_metadata={"source": "crm"},
            labels={"env": "prod"},
            events=[
                _event(
                    actor="agent-1",
                    parent_event_id=None,
                    related_ids=["x"],
                    tags=["vip"],
                    labels={"priority": "high"},
                )
            ],
        )
        trace = TraceValidator().validate(raw)
        assert trace.domain == "call_center"
        assert trace.events[0].actor == "agent-1"

    def test_accepts_timestamp_with_offset(self) -> None:
        raw = _trace(events=[_event(timestamp="2026-04-20T09:00:00+09:00")])
        trace = TraceValidator().validate(raw)
        assert trace.events[0].timestamp == "2026-04-20T09:00:00+09:00"

    def test_accepts_timestamp_with_fractional_seconds(self) -> None:
        raw = _trace(events=[_event(timestamp="2026-04-20T09:00:00.123456Z")])
        trace = TraceValidator().validate(raw)
        assert trace.events[0].timestamp == "2026-04-20T09:00:00.123456Z"

    def test_accepts_fixture_trace(self) -> None:
        import json
        import pathlib
        fixture = pathlib.Path(__file__).parent.parent / "fixtures" / "trace.json"
        raw = json.loads(fixture.read_text())
        trace = TraceValidator().validate(raw)
        assert trace.trace_id == "fixture-001"
        assert len(trace.events) == 2


# ---------------------------------------------------------------------------
# Strict mode — error cases
# ---------------------------------------------------------------------------

class TestStrictErrors:
    def setup_method(self) -> None:
        self.v = TraceValidator(strict=True)

    def test_missing_trace_id(self) -> None:
        raw = {"events": [_event()]}
        with pytest.raises(TraceValidationError, match="trace_id"):
            self.v.validate(raw)

    def test_empty_trace_id(self) -> None:
        with pytest.raises(TraceValidationError, match="trace_id"):
            self.v.validate(_trace(trace_id=""))

    def test_missing_events_key(self) -> None:
        with pytest.raises(TraceValidationError, match="events"):
            self.v.validate({"trace_id": "t1"})

    def test_empty_events_list(self) -> None:
        with pytest.raises(TraceValidationError, match="events"):
            self.v.validate(_trace(events=[]))

    def test_missing_event_id(self) -> None:
        ev = _event()
        del ev["event_id"]
        with pytest.raises(TraceValidationError, match="event_id"):
            self.v.validate(_trace(events=[ev]))

    def test_empty_event_id(self) -> None:
        with pytest.raises(TraceValidationError, match="event_id"):
            self.v.validate(_trace(events=[_event(event_id="")]))

    def test_missing_sequence_no(self) -> None:
        ev = _event()
        del ev["sequence_no"]
        with pytest.raises(TraceValidationError, match="sequence_no"):
            self.v.validate(_trace(events=[ev]))

    def test_sequence_no_none(self) -> None:
        with pytest.raises(TraceValidationError, match="sequence_no"):
            self.v.validate(_trace(events=[_event(sequence_no=None)]))

    def test_invalid_timestamp_plain_date(self) -> None:
        with pytest.raises(TraceValidationError, match="timestamp"):
            self.v.validate(_trace(events=[_event(timestamp="2026-04-20")]))

    def test_invalid_timestamp_no_timezone(self) -> None:
        with pytest.raises(TraceValidationError, match="timestamp"):
            self.v.validate(_trace(events=[_event(timestamp="2026-04-20T09:00:00")]))

    def test_invalid_timestamp_garbage(self) -> None:
        with pytest.raises(TraceValidationError, match="timestamp"):
            self.v.validate(_trace(events=[_event(timestamp="not-a-timestamp")]))

    def test_invalid_timestamp_missing(self) -> None:
        ev = _event()
        del ev["timestamp"]
        with pytest.raises(TraceValidationError, match="timestamp"):
            self.v.validate(_trace(events=[ev]))

    def test_non_dict_payload_string(self) -> None:
        with pytest.raises(TraceValidationError, match="payload"):
            self.v.validate(_trace(events=[_event(payload="text")]))

    def test_non_dict_payload_list(self) -> None:
        with pytest.raises(TraceValidationError, match="payload"):
            self.v.validate(_trace(events=[_event(payload=[1, 2, 3])]))

    def test_duplicate_event_id(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1),
            _event(event_id="e1", sequence_no=2),
        ]
        with pytest.raises(TraceValidationError, match="event_id"):
            self.v.validate(_trace(events=events))

    def test_duplicate_sequence_no(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1),
            _event(event_id="e2", sequence_no=1),
        ]
        with pytest.raises(TraceValidationError, match="sequence_no"):
            self.v.validate(_trace(events=events))

    def test_unknown_event_type(self) -> None:
        with pytest.raises(TraceValidationError, match="event type"):
            self.v.validate(_trace(events=[_event(type="unknown_type")]))

    def test_unknown_event_type_empty_string(self) -> None:
        with pytest.raises(TraceValidationError, match="event type"):
            self.v.validate(_trace(events=[_event(type="")]))

    def test_non_dict_event_entry(self) -> None:
        with pytest.raises(TraceValidationError):
            self.v.validate(_trace(events=["not_a_dict"]))


# ---------------------------------------------------------------------------
# Lenient mode — behaviour confirmation
# ---------------------------------------------------------------------------

class TestLenientMode:
    def setup_method(self) -> None:
        self.v = TraceValidator(strict=False)

    def test_unknown_type_maps_to_context(self) -> None:
        raw = _trace(events=[_event(type="unknown_type")])
        trace = self.v.validate(raw)
        assert trace.events[0].type == "context"

    def test_multiple_unknown_types_all_map_to_context(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1, type="foo"),
            _event(event_id="e2", sequence_no=2, type="bar"),
        ]
        trace = self.v.validate(_trace(events=events))
        assert all(ev.type == "context" for ev in trace.events)

    def test_known_types_unchanged_in_lenient(self) -> None:
        raw = _trace(events=[_event(type="decision")])
        trace = self.v.validate(raw)
        assert trace.events[0].type == "decision"

    def test_still_raises_on_missing_trace_id(self) -> None:
        with pytest.raises(TraceValidationError, match="trace_id"):
            self.v.validate({"events": [_event()]})

    def test_still_raises_on_empty_events(self) -> None:
        with pytest.raises(TraceValidationError, match="events"):
            self.v.validate(_trace(events=[]))

    def test_still_raises_on_missing_event_id(self) -> None:
        ev = _event()
        del ev["event_id"]
        with pytest.raises(TraceValidationError, match="event_id"):
            self.v.validate(_trace(events=[ev]))

    def test_still_raises_on_invalid_timestamp(self) -> None:
        with pytest.raises(TraceValidationError, match="timestamp"):
            self.v.validate(_trace(events=[_event(timestamp="2026-04-20")]))

    def test_still_raises_on_duplicate_event_id(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1),
            _event(event_id="e1", sequence_no=2),
        ]
        with pytest.raises(TraceValidationError, match="event_id"):
            self.v.validate(_trace(events=events))

    def test_still_raises_on_duplicate_sequence_no(self) -> None:
        events = [
            _event(event_id="e1", sequence_no=1),
            _event(event_id="e2", sequence_no=1),
        ]
        with pytest.raises(TraceValidationError, match="sequence_no"):
            self.v.validate(_trace(events=events))

    def test_still_raises_on_non_dict_payload(self) -> None:
        with pytest.raises(TraceValidationError, match="payload"):
            self.v.validate(_trace(events=[_event(payload="bad")]))
