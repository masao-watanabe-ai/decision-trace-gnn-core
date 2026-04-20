"""Task heads for DecisionTraceGNN."""
from __future__ import annotations

import torch
from torch import nn


class ClassificationHead(nn.Module):
    """Linear head for graph-level or node-level classification.

    Input  : [B, in_dim]
    Output : [B, num_classes]  (logits — apply softmax externally)
    """

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class EmbeddingHead(nn.Module):
    """Projects hidden embeddings into a fixed-size representation space.

    Drop-in for contrastive / retrieval tasks.

    Input  : [B, in_dim]
    Output : [B, embed_dim]
    """

    def __init__(self, in_dim: int, embed_dim: int = 64) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class AnomalyHead(nn.Module):
    """Outputs per-graph anomaly scores in [0, 1] via sigmoid.

    Input  : [B, in_dim]
    Output : [B, 1]
    """

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(x))
