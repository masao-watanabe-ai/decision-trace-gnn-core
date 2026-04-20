"""TraceGraphDataset and trace-level split utilities."""
from __future__ import annotations

import random
from typing import Any

import torch
from torch_geometric.data import Data

from dtgnn_core.features.encoder import FeatureEncoder
from dtgnn_core.graph.builder import TraceGraphBuilder
from dtgnn_core.graph.pyg_adapter import PyGAdapter


def _extract_label_str(raw_trace: dict[str, Any]) -> str | None:
    """Return decision_type from the first decision-type event that has one."""
    for event in raw_trace.get("events", []):
        if event.get("type") == "decision":
            dt = event.get("payload", {}).get("decision_type")
            if dt is not None:
                return str(dt)
    return None


def _build_label_mapping(raw_traces: list[dict[str, Any]]) -> dict[str, int]:
    seen: list[str] = []
    for t in raw_traces:
        lbl = _extract_label_str(t)
        if lbl is not None and lbl not in seen:
            seen.append(lbl)
    return {lbl: i for i, lbl in enumerate(sorted(seen))}


class TraceGraphDataset:
    """Converts raw trace dicts to a list of PyG Data objects with integer labels.

    Parameters
    ----------
    raw_traces:
        List of raw trace dicts (as would be loaded from JSON).
    label_mapping:
        str → int mapping for the classification target.  Built automatically
        when ``None`` (alphabetical order for reproducibility).
    builder_mode:
        Passed to TraceGraphBuilder — "strict" | "lenient" | "semantic_enriched".
    encoder:
        FeatureEncoder instance.  A default one is created when ``None``.
    """

    def __init__(
        self,
        raw_traces: list[dict[str, Any]],
        *,
        label_mapping: dict[str, int] | None = None,
        builder_mode: str = "semantic_enriched",
        encoder: FeatureEncoder | None = None,
    ) -> None:
        if label_mapping is None:
            label_mapping = _build_label_mapping(raw_traces)
        self.label_mapping: dict[str, int] = label_mapping

        if encoder is None:
            encoder = FeatureEncoder()
        self._encoder = encoder

        builder = TraceGraphBuilder(mode=builder_mode)
        adapter = PyGAdapter(encoder=encoder)

        self._data: list[Data] = []
        self._skipped: int = 0
        for raw in raw_traces:
            lbl_str = _extract_label_str(raw)
            lbl_int: int | None = label_mapping.get(lbl_str) if lbl_str is not None else None  # type: ignore[arg-type]
            y_tensor = torch.tensor([lbl_int], dtype=torch.long) if lbl_int is not None else None
            try:
                canonical = builder.from_raw(raw)
                data = adapter.to_data(canonical, y=y_tensor)
            except Exception:
                self._skipped += 1
                continue
            self._data.append(data)

    # ------------------------------------------------------------------
    # Sequence protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> Data:
        return self._data[idx]

    def __iter__(self):
        return iter(self._data)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def num_classes(self) -> int:
        return len(self.label_mapping)

    @property
    def skipped(self) -> int:
        """Number of traces that failed to convert."""
        return self._skipped

    def class_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {i: 0 for i in range(self.num_classes)}
        for data in self._data:
            if data.y is not None:
                lbl = int(data.y.flatten()[0].item())
                counts[lbl] = counts.get(lbl, 0) + 1
        return counts

    def to_list(self) -> list[Data]:
        return list(self._data)


def split_traces(
    raw_traces: list[dict[str, Any]],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Reproducible trace-level train / val / test split.

    Splitting is done at trace level to avoid event-level leakage.

    Parameters
    ----------
    raw_traces:
        Full dataset of raw trace dicts.
    train_ratio, val_ratio:
        Proportions for train and validation.  test = 1 - train - val.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    (train, val, test) lists of raw trace dicts.
    """
    if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1:
        raise ValueError("train_ratio and val_ratio must be in (0, 1)")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1")

    rng = random.Random(seed)
    shuffled = list(raw_traces)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    return train, val, test
