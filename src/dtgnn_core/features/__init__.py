"""Feature engineering package."""
from dtgnn_core.features.encoder import FEATURE_SCHEMA_VERSION, FeatureEncoder
from dtgnn_core.features.numeric import (
    NUMERIC_FIELDS,
    extract_numeric_features,
    extract_numeric_payload,
)
from dtgnn_core.features.text import TextEncoder, ZeroTextEncoder

__all__ = [
    "FEATURE_SCHEMA_VERSION",
    "NUMERIC_FIELDS",
    "FeatureEncoder",
    "TextEncoder",
    "ZeroTextEncoder",
    "extract_numeric_features",
    "extract_numeric_payload",
]
