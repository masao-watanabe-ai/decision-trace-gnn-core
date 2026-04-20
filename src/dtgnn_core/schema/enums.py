from enum import StrEnum


class EventType(StrEnum):
    EVENT = "event"
    SIGNAL = "signal"
    DECISION = "decision"
    BOUNDARY = "boundary"
    HUMAN = "human"
    ACTION = "action"
    OUTCOME = "outcome"
    CONTEXT = "context"


class EdgeType(StrEnum):
    FOLLOWS = "follows"
    INTERPRETED_AS = "interpreted_as"
    LEADS_TO = "leads_to"
    CONSTRAINED_BY = "constrained_by"
    REVIEWED_BY = "reviewed_by"
    EXECUTED_AS = "executed_as"
    RESULTS_IN = "results_in"
    CONTEXT_FOR = "context_for"


# Alphabetically stable index mappings — shared by encoder and pyg_adapter
# (sorted() of StrEnum gives alphabetical order of the string values)
NODE_TYPE_INDEX: dict[str, int] = {str(t): i for i, t in enumerate(sorted(EventType))}
EDGE_TYPE_INDEX: dict[str, int] = {str(t): i for i, t in enumerate(sorted(EdgeType))}

NUM_NODE_TYPES: int = len(NODE_TYPE_INDEX)
NUM_EDGE_TYPES: int = len(EDGE_TYPE_INDEX)
