from typing import Any

from pydantic import BaseModel, Field


class TraceEvent(BaseModel):
    event_id: str
    sequence_no: int
    type: str
    timestamp: str
    payload: dict[str, Any] = Field(default_factory=dict)
    actor: str | None = None
    parent_event_id: str | None = None
    related_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    labels: dict[str, Any] = Field(default_factory=dict)


class TraceRecord(BaseModel):
    trace_id: str
    events: list[TraceEvent]
    domain: str | None = None
    trace_metadata: dict[str, Any] = Field(default_factory=dict)
    outcome: dict[str, Any] = Field(default_factory=dict)
    labels: dict[str, Any] = Field(default_factory=dict)
