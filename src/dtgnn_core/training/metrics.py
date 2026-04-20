"""Pure evaluation metric functions."""
from __future__ import annotations

import torch


def accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of correctly classified samples.

    Parameters
    ----------
    preds:
        Integer predicted class indices — shape [N].
    labels:
        Integer ground-truth class indices — shape [N].
    """
    if labels.numel() == 0:
        return 0.0
    return float((preds == labels).float().mean().item())


def macro_f1(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> float:
    """Unweighted (macro) average F1 across all classes.

    Classes with no true positives and no predicted positives contribute 0
    to the macro average (sklearn convention).
    """
    if labels.numel() == 0:
        return 0.0

    f1_sum = 0.0
    n_valid = 0
    for c in range(num_classes):
        tp = int(((preds == c) & (labels == c)).sum().item())
        fp = int(((preds == c) & (labels != c)).sum().item())
        fn = int(((preds != c) & (labels == c)).sum().item())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall > 0:
            f1_sum += 2 * precision * recall / (precision + recall)
            n_valid += 1
    if n_valid == 0:
        return 0.0
    return f1_sum / num_classes


def top_k_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    k: int = 2,
) -> float:
    """Fraction of samples where the true label is in the top-k predicted classes.

    Parameters
    ----------
    logits:
        Raw model output — shape [N, num_classes].
    labels:
        Integer ground-truth class indices — shape [N].
    k:
        Number of top predictions to consider.
    """
    if labels.numel() == 0:
        return 0.0
    k = min(k, logits.size(-1))
    top_k = logits.topk(k, dim=-1).indices  # [N, k]
    correct = top_k.eq(labels.unsqueeze(1)).any(dim=1)
    return float(correct.float().mean().item())
