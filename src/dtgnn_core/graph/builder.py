"""TraceGraphBuilder: populates CanonicalTrace.edges from CanonicalTrace.nodes."""
from __future__ import annotations

from typing import Any, Literal

from dtgnn_core.graph.edges import (
    SEMANTIC_EDGE_RULES,
    make_follows_edge,
    make_semantic_edge,
)
from dtgnn_core.schema.canonical_schema import CanonicalEdge, CanonicalNode, CanonicalTrace

BuilderMode = Literal["strict", "lenient", "semantic_enriched"]
_VALID_MODES: frozenset[str] = frozenset({"strict", "lenient", "semantic_enriched"})


class TraceGraphBuilder:
    """Convert a CanonicalTrace (empty edges) into a graph-ready CanonicalTrace.

    Modes
    -----
    strict            Only sequential ``follows`` edges.
    lenient           ``follows`` + semantic edges for *adjacent* node pairs.
    semantic_enriched ``follows`` + semantic edges for *all* matching node pairs.

    All generated edges carry ``metadata={"inferred": True}``.
    """

    def __init__(self, mode: BuilderMode = "semantic_enriched") -> None:
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Unknown builder mode: {mode!r}. Must be one of {sorted(_VALID_MODES)}"
            )
        self.mode: BuilderMode = mode

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        trace: CanonicalTrace,
        *,
        cutoff_sequence_no: int | None = None,
        target_event_id: str | None = None,
    ) -> CanonicalTrace:
        """Return a new CanonicalTrace with edges populated.

        Parameters
        ----------
        trace:
            Canonical trace produced by TraceNormalizer (edges list is ignored).
        cutoff_sequence_no:
            If set, include only nodes whose sequence_no <= cutoff.
        target_event_id:
            If set, include only nodes up to and including the named event.
            When both cutoffs are given the more restrictive (lower) applies.
        """
        nodes = _apply_cutoff(trace.nodes, cutoff_sequence_no, target_event_id)
        edges = self._build_edges(nodes)
        return trace.model_copy(update={"nodes": nodes, "edges": edges})

    # ------------------------------------------------------------------
    # Convenience: accept raw dict via normalizer
    # ------------------------------------------------------------------

    @classmethod
    def from_raw(
        cls,
        raw: dict[str, Any],
        mode: BuilderMode = "semantic_enriched",
        strict: bool = True,
    ) -> CanonicalTrace:
        """Normalise *raw* trace then build the graph in one call."""
        from dtgnn_core.ingest.normalizer import TraceNormalizer
        ct = TraceNormalizer(strict=strict).normalize(raw)
        return cls(mode=mode).build(ct)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_edges(self, nodes: list[CanonicalNode]) -> list[CanonicalEdge]:
        n = len(nodes)
        edges: list[CanonicalEdge] = []

        # ── Follows edges (all modes) ──────────────────────────────────
        for i in range(n - 1):
            edges.append(make_follows_edge(nodes[i], nodes[i + 1]))

        if self.mode == "strict":
            return edges

        # ── Adjacent semantic edges (lenient + semantic_enriched) ──────
        for i in range(n - 1):
            rule = SEMANTIC_EDGE_RULES.get((nodes[i].node_type, nodes[i + 1].node_type))
            if rule:
                edges.append(make_semantic_edge(nodes[i], nodes[i + 1], rule))

        if self.mode == "lenient":
            return edges

        # ── Non-adjacent semantic edges (semantic_enriched only) ────────
        for i in range(n):
            for j in range(i + 2, n):
                rule = SEMANTIC_EDGE_RULES.get((nodes[i].node_type, nodes[j].node_type))
                if rule:
                    edges.append(make_semantic_edge(nodes[i], nodes[j], rule))

        return edges


# ------------------------------------------------------------------
# Module-level helper
# ------------------------------------------------------------------

def _apply_cutoff(
    nodes: list[CanonicalNode],
    cutoff_sequence_no: int | None,
    target_event_id: str | None,
) -> list[CanonicalNode]:
    effective = cutoff_sequence_no

    if target_event_id is not None:
        for n in nodes:
            if n.node_id == target_event_id:
                if effective is None or n.sequence_no < effective:
                    effective = n.sequence_no
                break  # nodes are ordered; stop at first match

    if effective is None:
        return list(nodes)

    return [n for n in nodes if n.sequence_no <= effective]
