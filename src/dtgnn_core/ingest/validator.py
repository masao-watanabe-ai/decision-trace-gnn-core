from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from dtgnn_core.schema.enums import EventType
from dtgnn_core.schema.trace_schema import TraceRecord

_VALID_EVENT_TYPES: frozenset[str] = frozenset(EventType)


class TraceValidationError(ValueError):
    """Raised when a trace fails structural or semantic validation."""


class TraceValidator:
    def __init__(self, strict: bool = True) -> None:
        self.strict = strict

    def validate(self, raw: dict[str, Any]) -> TraceRecord:
        normalized = self._pre_validate(raw)
        try:
            trace = TraceRecord.model_validate(normalized)
        except PydanticValidationError as exc:
            raise TraceValidationError(str(exc)) from exc
        self._check_duplicates(trace)
        return trace

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _pre_validate(self, raw: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise TraceValidationError("trace must be a dict")

        if not raw.get("trace_id"):
            raise TraceValidationError("missing required field: trace_id")

        events = raw.get("events")
        if not events:
            raise TraceValidationError("missing or empty required field: events")

        normalized_events: list[dict[str, Any]] = []
        for i, event in enumerate(events):
            normalized_events.append(self._validate_event(event, index=i))

        return {**raw, "events": normalized_events}

    def _validate_event(self, event: Any, *, index: int) -> dict[str, Any]:
        if not isinstance(event, dict):
            raise TraceValidationError(f"events[{index}] must be a dict")

        if not event.get("event_id"):
            raise TraceValidationError(f"events[{index}] missing required field: event_id")

        if "sequence_no" not in event or event["sequence_no"] is None:
            raise TraceValidationError(f"events[{index}] missing required field: sequence_no")

        ts = event.get("timestamp")
        if not ts or not _is_valid_timestamp(ts):
            raise TraceValidationError(
                f"events[{index}] invalid timestamp (ISO 8601 with timezone required): {ts!r}"
            )

        payload = event.get("payload")
        if payload is not None and not isinstance(payload, dict):
            raise TraceValidationError(
                f"events[{index}] payload must be a dict, got {type(payload).__name__}"
            )

        event_type = event.get("type")
        if event_type not in _VALID_EVENT_TYPES:
            if self.strict:
                raise TraceValidationError(
                    f"events[{index}] unknown event type: {event_type!r}. "
                    f"Supported: {sorted(_VALID_EVENT_TYPES)}"
                )
            return {**event, "type": EventType.CONTEXT}

        return event

    def _check_duplicates(self, trace: TraceRecord) -> None:
        seen_ids: set[str] = set()
        seen_seqs: set[int] = set()
        for event in trace.events:
            if event.event_id in seen_ids:
                raise TraceValidationError(f"duplicate event_id within trace: {event.event_id!r}")
            if event.sequence_no in seen_seqs:
                raise TraceValidationError(
                    f"duplicate sequence_no within trace: {event.sequence_no}"
                )
            seen_ids.add(event.event_id)
            seen_seqs.add(event.sequence_no)


def _is_valid_timestamp(ts: str) -> bool:
    """Return True for ISO 8601 datetimes that include timezone information."""
    try:
        dt = datetime.fromisoformat(ts)
        return dt.tzinfo is not None
    except (ValueError, TypeError):
        return False
