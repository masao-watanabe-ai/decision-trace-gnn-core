from typing import Any

from pydantic import BaseModel, Field


class CanonicalNode(BaseModel):
    node_id: str
    node_type: str
    sequence_no: int
    timestamp: str
    actor: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    labels: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CanonicalEdge(BaseModel):
    edge_id: str
    source: str
    target: str
    edge_type: str
    time_delta_sec: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CanonicalTrace(BaseModel):
    trace_id: str
    domain: str | None = None
    nodes: list[CanonicalNode] = Field(default_factory=list)
    edges: list[CanonicalEdge] = Field(default_factory=list)
    labels: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
