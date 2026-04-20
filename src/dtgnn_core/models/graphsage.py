"""GraphSAGE baseline model for next-decision prediction on trace graphs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

from dtgnn_core.models.heads import ClassificationHead
from dtgnn_core.models.pooling import pool_graph


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class GraphSAGEConfig:
    """Hyperparameters and task settings for DecisionTraceGNN.

    Defaults match the v0.1 specification:
      hidden_dim=128, num_layers=2, dropout=0.2, binary classification.
    """

    in_channels: int = 13       # FeatureEncoder.node_feature_dim (default)
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    num_classes: int = 2        # binary: next decision present (1) / absent (0)
    pooling: str = "mean"       # "mean" | "max"
    task: str = "next_decision"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GraphSAGEConfig:
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in valid})


# ---------------------------------------------------------------------------
# Model output
# ---------------------------------------------------------------------------

@dataclass
class ModelOutput:
    """Structured output from DecisionTraceGNN.forward()."""

    logits: torch.Tensor           # [B, num_classes]
    embedding: torch.Tensor        # [B, hidden_dim]  — graph-level
    node_embeddings: torch.Tensor  # [total_nodes, hidden_dim]  — per-node

    def probabilities(self) -> torch.Tensor:
        """Softmax class probabilities — [B, num_classes]."""
        return torch.softmax(self.logits, dim=-1)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DecisionTraceGNN(nn.Module):
    """GraphSAGE baseline for trace-level next-decision prediction.

    Architecture
    ------------
    x  →  [SAGEConv → ReLU → Dropout] × num_layers
       →  global pooling  →  ClassificationHead  →  logits [B, num_classes]

    The ``encode()`` method exposes node-level embeddings without the head,
    which is useful for anomaly detection and embedding-based retrieval.

    Serialisation
    -------------
    ``get_config()`` returns a plain dict suitable for ``torch.save`` or YAML.
    Reconstruct with ``DecisionTraceGNN(GraphSAGEConfig.from_dict(cfg))``.
    """

    def __init__(self, config: GraphSAGEConfig | None = None) -> None:
        super().__init__()
        if config is None:
            config = GraphSAGEConfig()
        if config.num_layers < 1:
            raise ValueError(f"num_layers must be ≥ 1, got {config.num_layers}")

        self.config = config

        # GraphSAGE encoder — first layer projects from in_channels
        dims = [config.in_channels] + [config.hidden_dim] * config.num_layers
        self.convs = nn.ModuleList(
            [SAGEConv(in_d, out_d) for in_d, out_d in zip(dims[:-1], dims[1:])]
        )
        self.dropout = nn.Dropout(config.dropout)

        # Task head
        self.head = ClassificationHead(config.hidden_dim, config.num_classes)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def forward(self, data: Data) -> ModelOutput:
        """Full forward pass → ModelOutput with logits, embedding, node_embeddings."""
        node_emb = self.encode(data)
        batch = _resolve_batch(node_emb, data)
        graph_emb = pool_graph(node_emb, batch, method=self.config.pooling)
        logits = self.head(graph_emb)
        return ModelOutput(
            logits=logits,
            embedding=graph_emb,
            node_embeddings=node_emb,
        )

    def encode(self, data: Data) -> torch.Tensor:
        """GNN encoder only — returns node embeddings [total_nodes, hidden_dim].

        Useful for anomaly scoring and embedding retrieval without
        committing to a specific task head.
        """
        x, edge_index = data.x, data.edge_index
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = self.dropout(x)
        return x

    def get_config(self) -> dict[str, Any]:
        """Return serialisable config dict (round-trips via GraphSAGEConfig.from_dict)."""
        return self.config.to_dict()


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------

def _resolve_batch(x: torch.Tensor, data: Data) -> torch.Tensor:
    """Return data.batch; synthesise a single-graph batch tensor when absent."""
    batch = getattr(data, "batch", None)
    if batch is None:
        return torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    return batch
