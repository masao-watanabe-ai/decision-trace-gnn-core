"""Graph pooling helpers for DecisionTraceGNN."""
from __future__ import annotations

import torch
from torch_geometric.nn import global_max_pool, global_mean_pool


def pool_graph(
    node_embeddings: torch.Tensor,
    batch: torch.Tensor,
    method: str = "mean",
) -> torch.Tensor:
    """Aggregate node embeddings to graph-level vectors.

    Parameters
    ----------
    node_embeddings : [total_nodes, hidden_dim]
    batch           : [total_nodes] — node→graph assignment (0-indexed)
    method          : "mean" | "max"

    Returns
    -------
    [num_graphs, hidden_dim]
    """
    if method == "mean":
        return global_mean_pool(node_embeddings, batch)
    if method == "max":
        return global_max_pool(node_embeddings, batch)
    raise ValueError(f"Unknown pooling method: {method!r}. Choose 'mean' or 'max'.")


def get_target_node_embedding(
    node_embeddings: torch.Tensor,
    batch: torch.Tensor,
    node_types: list[str],
    target_type: str = "decision",
) -> torch.Tensor:
    """Pool embeddings of *target_type* nodes; fall back to global mean.

    Useful for next-decision prediction: select only decision nodes,
    then average them per graph.  Falls back to global mean when no
    target-type node is present in a graph.
    """
    mask = torch.tensor(
        [t == target_type for t in node_types],
        dtype=torch.bool,
        device=node_embeddings.device,
    )
    if not mask.any():
        return global_mean_pool(node_embeddings, batch)
    return global_mean_pool(node_embeddings[mask], batch[mask])
