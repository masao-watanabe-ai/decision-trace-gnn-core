"""Text encoding interface and v0.1 zero-vector stub."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class TextEncoder(Protocol):
    """Structural interface for text encoders.

    Implementations
    ---------------
    ZeroTextEncoder  – v0.1 placeholder (zero vector, no model loaded)
    SentenceTransformerEncoder – drop-in replacement for Step 6+
    """

    output_dim: int

    def encode(self, text: str) -> list[float]:
        """Return a float vector of length *output_dim*."""
        ...


class ZeroTextEncoder:
    """Placeholder encoder: always returns a zero vector of fixed length.

    Usage
    -----
    encoder = ZeroTextEncoder(output_dim=0)   # disables text features (default)
    encoder = ZeroTextEncoder(output_dim=384) # reserves space for future model

    Replace with a real TextEncoder implementation without changing the
    FeatureEncoder API.
    """

    def __init__(self, output_dim: int = 0) -> None:
        self.output_dim = output_dim

    def encode(self, text: str) -> list[float]:  # noqa: ARG002 (text unused intentionally)
        return [0.0] * self.output_dim
