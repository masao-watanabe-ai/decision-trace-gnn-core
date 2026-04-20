"""Unit tests for TraceGraphBuilder (edges.py + builder.py)."""
from __future__ import annotations

import pytest

from dtgnn_core.graph.builder import TraceGraphBuilder
from dtgnn_core.schema.canonical_schema import CanonicalNode, CanonicalTrace


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BASE_TS = "2026-04-20T09:00:0{}Z"  # fill digit for easy sequence


def _node(
    node_id: str,
    node_type: str,
    sequence_no: int,
    timestamp: str | None = None,
) -> CanonicalNode:
    ts = timestamp or f"2026-04-20T09:00:{sequence_no:02d}Z"
    return CanonicalNode(
        node_id=node_id,
        node_type=node_type,
        sequence_no=sequence_no,
        timestamp=ts,
    )


def _trace(*nodes: CanonicalNode, trace_id: str = "t1") -> CanonicalTrace:
    return CanonicalTrace(trace_id=trace_id, nodes=list(nodes), edges=[])


def _build(trace: CanonicalTrace, mode: str = "semantic_enriched", **kw) -> CanonicalTrace:
    return TraceGraphBuilder(mode=mode).build(trace, **kw)


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------

class TestConstructor:
    def test_default_mode_is_semantic_enriched(self) -> None:
        b = TraceGraphBuilder()
        assert b.mode == "semantic_enriched"

    def test_invalid_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown builder mode"):
            TraceGraphBuilder(mode="bad_mode")  # type: ignore[arg-type]

    def test_valid_modes_accepted(self) -> None:
        for m in ("strict", "lenient", "semantic_enriched"):
            TraceGraphBuilder(mode=m)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Follows edge generation
# ---------------------------------------------------------------------------

class TestFollowsEdges:
    def test_single_node_has_no_edges(self) -> None:
        ct = _build(_trace(_node("e1", "event", 1)))
        assert ct.edges == []

    def test_two_nodes_one_follows_edge(self) -> None:
        ct = _build(_trace(_node("e1", "event", 1), _node("e2", "event", 2)))
        follows = [e for e in ct.edges if e.edge_type == "follows"]
        assert len(follows) == 1

    def test_three_nodes_two_follows_edges(self) -> None:
        ct = _build(_trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        ))
        follows = [e for e in ct.edges if e.edge_type == "follows"]
        assert len(follows) == 2

    def test_follows_edge_source_and_target(self) -> None:
        ct = _build(_trace(_node("e1", "event", 1), _node("e2", "signal", 2)))
        follows = [e for e in ct.edges if e.edge_type == "follows"][0]
        assert follows.source == "e1"
        assert follows.target == "e2"

    def test_follows_edge_id_format(self) -> None:
        ct = _build(_trace(_node("e1", "event", 1), _node("e2", "signal", 2)))
        follows = [e for e in ct.edges if e.edge_type == "follows"][0]
        assert follows.edge_id == "e1->e2:follows"

    def test_follows_present_in_all_modes(self) -> None:
        nodes = [_node("e1", "event", 1), _node("e2", "event", 2)]
        for mode in ("strict", "lenient", "semantic_enriched"):
            ct = _build(_trace(*nodes), mode=mode)
            assert any(e.edge_type == "follows" for e in ct.edges), f"mode={mode}"


# ---------------------------------------------------------------------------
# Strict mode
# ---------------------------------------------------------------------------

class TestStrictMode:
    def test_strict_has_only_follows_edges(self) -> None:
        ct = _build(_trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
        ), mode="strict")
        assert all(e.edge_type == "follows" for e in ct.edges)

    def test_strict_no_semantic_edges_even_for_matching_types(self) -> None:
        # event→signal would normally get interpreted_as, but not in strict
        ct = _build(_trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
        ), mode="strict")
        semantic = [e for e in ct.edges if e.edge_type != "follows"]
        assert semantic == []

    def test_strict_three_nodes_two_edges_total(self) -> None:
        ct = _build(_trace(
            _node("e1", "context", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        ), mode="strict")
        assert len(ct.edges) == 2


# ---------------------------------------------------------------------------
# Lenient mode
# ---------------------------------------------------------------------------

class TestLenientMode:
    def test_lenient_adds_adjacent_semantic_edge(self) -> None:
        ct = _build(_trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
        ), mode="lenient")
        types = {e.edge_type for e in ct.edges}
        assert "interpreted_as" in types

    def test_lenient_no_non_adjacent_semantic_edges(self) -> None:
        # context(1) → signal(2) → decision(3)
        # non-adjacent: context→decision (context_for) should NOT appear in lenient
        ct = _build(_trace(
            _node("e1", "context", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        ), mode="lenient")
        non_adj_ctx_for = [
            e for e in ct.edges
            if e.edge_type == "context_for" and e.source == "e1" and e.target == "e3"
        ]
        assert non_adj_ctx_for == []

    def test_lenient_three_nodes_context_signal_decision_four_edges(self) -> None:
        # follows: e1→e2, e2→e3 (2)
        # adjacent semantic: e1→e2 context_for, e2→e3 leads_to (2)
        ct = _build(_trace(
            _node("e1", "context", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        ), mode="lenient")
        assert len(ct.edges) == 4

    def test_lenient_no_semantic_edge_when_no_rule(self) -> None:
        # event→event has no semantic rule
        ct = _build(_trace(
            _node("e1", "event", 1),
            _node("e2", "event", 2),
        ), mode="lenient")
        assert len(ct.edges) == 1  # only follows


# ---------------------------------------------------------------------------
# Semantic-enriched mode
# ---------------------------------------------------------------------------

class TestSemanticEnrichedMode:
    def test_enriched_adds_non_adjacent_semantic_edges(self) -> None:
        # context(1) → signal(2) → decision(3)
        # non-adjacent: context→decision = context_for
        ct = _build(_trace(
            _node("e1", "context", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        ))
        non_adj = [
            e for e in ct.edges
            if e.source == "e1" and e.target == "e3"
        ]
        assert len(non_adj) == 1
        assert non_adj[0].edge_type == "context_for"

    def test_enriched_three_nodes_context_signal_decision_five_edges(self) -> None:
        # follows: 2 + adjacent semantic: 2 + non-adjacent: 1 = 5
        ct = _build(_trace(
            _node("e1", "context", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        ))
        assert len(ct.edges) == 5

    def test_enriched_two_nodes_same_as_lenient_count(self) -> None:
        # No non-adjacent pairs possible with 2 nodes
        nodes = [_node("e1", "event", 1), _node("e2", "signal", 2)]
        ct_l = _build(_trace(*nodes), mode="lenient")
        ct_e = _build(_trace(*nodes), mode="semantic_enriched")
        assert len(ct_l.edges) == len(ct_e.edges)

    def test_enriched_full_chain_all_rules_fire(self) -> None:
        # event → signal → decision → action → outcome
        ct = _build(_trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
            _node("e4", "action", 4),
            _node("e5", "outcome", 5),
        ))
        edge_types = [e.edge_type for e in ct.edges]
        for expected in ("follows", "interpreted_as", "leads_to", "executed_as", "results_in"):
            assert expected in edge_types, f"missing {expected}"


# ---------------------------------------------------------------------------
# Semantic edge types
# ---------------------------------------------------------------------------

class TestSemanticEdgeTypes:
    def _check_adj_semantic(self, src_type: str, dst_type: str, expected_edge: str) -> None:
        ct = _build(_trace(_node("e1", src_type, 1), _node("e2", dst_type, 2)), mode="lenient")
        sem = [e for e in ct.edges if e.edge_type == expected_edge]
        assert len(sem) == 1, f"{src_type}→{dst_type} should produce {expected_edge}"

    def test_event_to_signal_interpreted_as(self) -> None:
        self._check_adj_semantic("event", "signal", "interpreted_as")

    def test_signal_to_decision_leads_to(self) -> None:
        self._check_adj_semantic("signal", "decision", "leads_to")

    def test_decision_to_boundary_constrained_by(self) -> None:
        self._check_adj_semantic("decision", "boundary", "constrained_by")

    def test_decision_to_human_reviewed_by(self) -> None:
        self._check_adj_semantic("decision", "human", "reviewed_by")

    def test_decision_to_action_executed_as(self) -> None:
        self._check_adj_semantic("decision", "action", "executed_as")

    def test_action_to_outcome_results_in(self) -> None:
        self._check_adj_semantic("action", "outcome", "results_in")

    def test_context_to_signal_context_for(self) -> None:
        self._check_adj_semantic("context", "signal", "context_for")

    def test_context_to_decision_context_for(self) -> None:
        self._check_adj_semantic("context", "decision", "context_for")


# ---------------------------------------------------------------------------
# Inferred metadata
# ---------------------------------------------------------------------------

class TestInferredMetadata:
    def test_all_follows_edges_have_inferred_true(self) -> None:
        ct = _build(_trace(_node("e1", "event", 1), _node("e2", "event", 2)), mode="strict")
        for e in ct.edges:
            assert e.metadata.get("inferred") is True, f"edge {e.edge_id} missing inferred"

    def test_all_semantic_edges_have_inferred_true(self) -> None:
        ct = _build(_trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
        ), mode="lenient")
        for e in ct.edges:
            assert e.metadata.get("inferred") is True, f"edge {e.edge_id} missing inferred"

    def test_inferred_true_in_enriched_mode(self) -> None:
        ct = _build(_trace(
            _node("e1", "context", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        ))
        for e in ct.edges:
            assert e.metadata.get("inferred") is True


# ---------------------------------------------------------------------------
# time_delta_sec
# ---------------------------------------------------------------------------

class TestTimeDelta:
    def test_follows_edge_time_delta(self) -> None:
        ct = _build(_trace(
            _node("e1", "event", 1, timestamp="2026-04-20T09:00:00Z"),
            _node("e2", "event", 2, timestamp="2026-04-20T09:00:05Z"),
        ), mode="strict")
        follows = ct.edges[0]
        assert follows.time_delta_sec == pytest.approx(5.0)

    def test_semantic_edge_time_delta(self) -> None:
        ct = _build(_trace(
            _node("e1", "event", 1, timestamp="2026-04-20T09:00:00Z"),
            _node("e2", "signal", 2, timestamp="2026-04-20T09:00:10Z"),
        ), mode="lenient")
        sem = [e for e in ct.edges if e.edge_type == "interpreted_as"][0]
        assert sem.time_delta_sec == pytest.approx(10.0)

    def test_non_adjacent_time_delta(self) -> None:
        # context(t=0) → signal(t=3) → decision(t=7)
        # non-adjacent edge: context→decision delta = 7s
        ct = _build(_trace(
            _node("e1", "context", 1, timestamp="2026-04-20T09:00:00Z"),
            _node("e2", "signal", 2, timestamp="2026-04-20T09:00:03Z"),
            _node("e3", "decision", 3, timestamp="2026-04-20T09:00:07Z"),
        ))
        non_adj = [e for e in ct.edges if e.source == "e1" and e.target == "e3"][0]
        assert non_adj.time_delta_sec == pytest.approx(7.0)

    def test_time_delta_with_offset_timezone(self) -> None:
        # +09:00 timestamps still compute correctly
        ct = _build(_trace(
            _node("e1", "event", 1, timestamp="2026-04-20T09:00:00+09:00"),
            _node("e2", "event", 2, timestamp="2026-04-20T09:00:30+09:00"),
        ), mode="strict")
        assert ct.edges[0].time_delta_sec == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Partial trace support
# ---------------------------------------------------------------------------

class TestPartialTrace:
    def _three_node_trace(self) -> CanonicalTrace:
        return _trace(
            _node("e1", "event", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        )

    def test_cutoff_sequence_no_limits_nodes(self) -> None:
        ct = _build(self._three_node_trace(), cutoff_sequence_no=2)
        assert len(ct.nodes) == 2
        assert all(n.sequence_no <= 2 for n in ct.nodes)

    def test_cutoff_sequence_no_limits_edges(self) -> None:
        ct = _build(self._three_node_trace(), mode="strict", cutoff_sequence_no=2)
        assert len(ct.edges) == 1  # only e1→e2

    def test_target_event_id_limits_nodes(self) -> None:
        ct = _build(self._three_node_trace(), target_event_id="e2")
        assert len(ct.nodes) == 2
        assert {n.node_id for n in ct.nodes} == {"e1", "e2"}

    def test_target_event_id_limits_edges(self) -> None:
        ct = _build(self._three_node_trace(), mode="strict", target_event_id="e2")
        assert len(ct.edges) == 1

    def test_target_first_node_results_in_no_edges(self) -> None:
        ct = _build(self._three_node_trace(), target_event_id="e1")
        assert ct.nodes[0].node_id == "e1"
        assert ct.edges == []

    def test_target_last_node_is_same_as_full(self) -> None:
        full = _build(self._three_node_trace(), mode="strict")
        cutoff = _build(self._three_node_trace(), mode="strict", target_event_id="e3")
        assert len(cutoff.nodes) == len(full.nodes)
        assert len(cutoff.edges) == len(full.edges)

    def test_both_cutoffs_more_restrictive_wins(self) -> None:
        # sequence_no cutoff=2 AND target_event_id="e3" (seq=3) → cutoff=2 wins
        ct = _build(self._three_node_trace(), cutoff_sequence_no=2, target_event_id="e3")
        assert len(ct.nodes) == 2

    def test_unknown_target_event_id_returns_full_trace(self) -> None:
        ct = _build(self._three_node_trace(), target_event_id="not-exist")
        assert len(ct.nodes) == 3

    def test_no_cutoff_returns_full_trace(self) -> None:
        ct = _build(self._three_node_trace())
        assert len(ct.nodes) == 3


# ---------------------------------------------------------------------------
# from_raw convenience method
# ---------------------------------------------------------------------------

class TestFromRaw:
    def test_from_raw_accepts_dict(self) -> None:
        raw = {
            "trace_id": "t1",
            "events": [
                {
                    "event_id": "e1",
                    "sequence_no": 1,
                    "type": "event",
                    "timestamp": "2026-04-20T09:00:00Z",
                    "payload": {},
                },
                {
                    "event_id": "e2",
                    "sequence_no": 2,
                    "type": "signal",
                    "timestamp": "2026-04-20T09:00:01Z",
                    "payload": {},
                },
            ],
        }
        ct = TraceGraphBuilder.from_raw(raw, mode="strict")
        assert ct.trace_id == "t1"
        assert len(ct.nodes) == 2
        assert len(ct.edges) == 1

    def test_from_raw_lenient_unknown_type(self) -> None:
        raw = {
            "trace_id": "t1",
            "events": [
                {
                    "event_id": "e1",
                    "sequence_no": 1,
                    "type": "unknown_type",
                    "timestamp": "2026-04-20T09:00:00Z",
                    "payload": {},
                }
            ],
        }
        ct = TraceGraphBuilder.from_raw(raw, mode="strict", strict=False)
        assert ct.nodes[0].node_type == "context"


# ---------------------------------------------------------------------------
# Edge uniqueness
# ---------------------------------------------------------------------------

class TestEdgeUniqueness:
    def test_edge_ids_are_unique(self) -> None:
        ct = _build(_trace(
            _node("e1", "context", 1),
            _node("e2", "signal", 2),
            _node("e3", "decision", 3),
        ))
        ids = [e.edge_id for e in ct.edges]
        assert len(ids) == len(set(ids))

    def test_no_self_loop_edges(self) -> None:
        ct = _build(_trace(
            _node("e1", "event", 1),
            _node("e2", "event", 2),
        ))
        assert all(e.source != e.target for e in ct.edges)
