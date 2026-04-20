"""Numeric feature extraction from event payloads."""
from __future__ import annotations

from typing import Any

# Ordered target fields — defines stable feature vector layout.
# Add new fields at the END to avoid shifting existing indices.
NUMERIC_FIELDS: tuple[str, ...] = (
    "confidence",
    "risk_score",
    "priority_score",
    "cost",
    "duration_sec",
)


def extract_numeric_payload(
    payload: dict[str, Any],
) -> tuple[list[float], list[float]]:
    """Extract NUMERIC_FIELDS from *payload*, with per-field missing flags.

    Returns
    -------
    values
        Float value for each field in NUMERIC_FIELDS order.
        0.0 when the field is absent or non-numeric.
    missing_flags
        1.0 when absent/non-numeric; 0.0 when present and valid.
    """
    values: list[float] = []
    flags: list[float] = []
    for field in NUMERIC_FIELDS:
        raw = payload.get(field)
        # bool is a subclass of int — exclude it explicitly
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            values.append(float(raw))
            flags.append(0.0)
        else:
            values.append(0.0)
            flags.append(1.0)
    return values, flags


def extract_numeric_features(payload: dict[str, Any]) -> dict[str, float]:
    """Return *all* numeric key-value pairs from *payload* (generic helper)."""
    return {
        k: float(v)
        for k, v in payload.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
