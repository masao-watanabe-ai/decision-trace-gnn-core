"""Training configuration dataclasses."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModelRef:
    """Lightweight reference to model hyperparameters stored inside TrainingConfig.

    Mirrors ``GraphSAGEConfig`` fields so a config dict is enough to reconstruct
    the model without importing model code at config-load time.
    """

    type: str = "graphsage"
    in_channels: int = 13       # FeatureEncoder.node_feature_dim (default)
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    num_classes: int = 2        # updated after label_mapping is built
    pooling: str = "mean"


@dataclass
class TrainingConfig:
    """Top-level training configuration.

    All sub-sections (model, data paths, …) live here so a single dict /
    YAML file round-trips cleanly.
    """

    task: str = "next_decision"
    seed: int = 42
    batch_size: int = 16
    learning_rate: float = 1e-3
    epochs: int = 20
    class_weighting: bool = True
    model: ModelRef = field(default_factory=ModelRef)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainingConfig:
        d = dict(d)  # shallow copy — don't mutate caller's dict
        model_d = d.pop("model", {})
        valid_top = set(cls.__dataclass_fields__)
        cfg = cls(**{k: v for k, v in d.items() if k in valid_top})
        if model_d:
            valid_m = set(ModelRef.__dataclass_fields__)
            cfg.model = ModelRef(**{k: v for k, v in model_d.items() if k in valid_m})
        return cfg
