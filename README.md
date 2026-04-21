# decision-trace-gnn-core

> *This is not learning from raw data. This is learning from decisions.*

A Python library for training Graph Neural Networks on **decision traces** — structured sequences of events, signals, and decisions produced by LLM-driven or rule-based systems.

v0.1 is a working baseline: validate a trace, build a graph, encode features, train a GraphSAGE model, and run inference via CLI or Python API.

---

## Overview

Decision traces capture how a system moved from inputs to a decision:

```
event → signal → decision → action → outcome
```

Each node carries typed features (confidence, risk score, actor, timestamp). Each edge carries relational semantics (follows, leads_to, constrained_by, results_in, ...).

`decision-trace-gnn-core` converts these traces into PyTorch Geometric graphs and trains a GraphSAGE model to predict the **next decision** for a partial trace.

---

## Why This Exists

LLM-driven systems generate rich decision traces that capture not just *what* happened, but *why*. Standard sequence models treat these as flat text. Graph models can capture the relational structure natively — who reviewed what, which signal led to which decision, which boundary constrained it.

This library provides the tooling to go from a raw trace JSON to a trained GNN — with a portable, reproducible artifact.

---

## What It Does (v0.1)

| Capability | Status |
|---|---|
| Trace validation — strict and lenient modes | ✅ |
| UTC normalization | ✅ |
| Graph building — `follows`, `leads_to`, semantic edges | ✅ |
| PyTorch Geometric conversion | ✅ |
| Feature encoding — numeric payload + type one-hot + timestamp | ✅ |
| GraphSAGE training with inverse-frequency class weighting | ✅ |
| Artifact saving — model + config + label mapping | ✅ |
| `dtgnn predict` — next-decision probabilities | ✅ |
| `dtgnn embed` — graph-level latent vector | ✅ |
| `dtgnn detect-anomaly` — entropy-based anomaly score | ✅ |
| GAT architecture | 🔜 v0.2 |
| Explainability (GNNExplainer) | 🔜 v0.2 |
| Viewer export helper | 🔜 v0.2 |
| `dtgnn train` CLI | 🔜 v0.2 |

---

## Quick Start

**Requirements:** Python 3.11+, PyTorch ≥ 2.2, PyTorch Geometric ≥ 2.5

```bash
# 1. Install
git clone https://github.com/your-org/decision-trace-gnn-core
cd decision-trace-gnn-core
pip install -e ".[dev]"

# 2. Train an example model → saves artifacts to artifacts/example/
python examples/train_example.py

# 3. Predict next decision for a trace
dtgnn predict --input examples/trace.json --artifacts artifacts/example/

# 4. Embed a trace into a 128-dim latent vector
dtgnn embed --input examples/trace.json --artifacts artifacts/example/

# 5. Score trace anomaly
dtgnn detect-anomaly --input examples/trace.json --artifacts artifacts/example/
```

Or with `make` (pass `PYTHON` if using pyenv or a virtualenv):

```bash
# Standard install
make train-example && make predict-example

# With pyenv
PYTHON="PYENV_VERSION=3.11.9 python" make train-example
PYTHON="PYENV_VERSION=3.11.9 python" make predict-example
PYTHON="PYENV_VERSION=3.11.9 python" make embed-example
PYTHON="PYENV_VERSION=3.11.9 python" make anomaly-example
```

---

## Training an Example Model

`train_example.py` loads `examples/training_traces.json` (12 call-center traces,
3 classes: `approve`, `escalate`, `reject`), splits into train/val, and saves artifacts.

```bash
python examples/train_example.py \
    --data   examples/training_traces.json \
    --output artifacts/example \
    --epochs 20
```

```
Loading examples/training_traces.json ...
  12 traces loaded

Label mapping : {'approve': 0, 'escalate': 1, 'reject': 2}
Train / val   : 8 / 1 traces
Class counts  : {0: 2, 1: 3, 2: 3}

  Epoch  16  loss=0.9916  acc=0.5000  f1=0.4222  | val_acc=1.0000
  Epoch  17  loss=0.9753  acc=0.7500  f1=0.5833  | val_acc=1.0000
  Epoch  18  loss=0.9676  acc=0.6250  f1=0.6111  | val_acc=1.0000
  Epoch  19  loss=0.9870  acc=0.6250  f1=0.4889  | val_acc=1.0000
  Epoch  20  loss=1.0154  acc=0.6250  f1=0.6349  | val_acc=1.0000

Artifacts saved → artifacts/example/
  feature_info.json
  label_mapping.json
  metrics.json
  model.pt
  model_config.json
  training_config.json
```

To use your own traces:

```bash
python examples/train_example.py \
    --data path/to/your/traces.json \
    --output artifacts/my-model \
    --epochs 50
```

Training traces must be a JSON array where each element has `trace_id` and `events`.
The label is read from `payload.decision_type` on the first `decision`-type event.

---

## CLI Usage

All three inference commands share the same interface:

```bash
dtgnn <command> \
    --input    <trace.json>    \   # single trace dict
    --artifacts <dir/>         \   # Trainer.save_artifacts() output
    [--output  <result.json>]      # write JSON result to file (optional)
```

The result is always printed to stdout as JSON, regardless of `--output`.

### predict

```bash
dtgnn predict --input examples/trace.json --artifacts artifacts/example/
```

### embed

```bash
dtgnn embed --input examples/trace.json --artifacts artifacts/example/
```

### detect-anomaly

```bash
dtgnn detect-anomaly --input examples/trace.json --artifacts artifacts/example/
```

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Invalid trace — JSON parse error or schema violation |
| 2 | Artifact loading failed — missing or corrupt files |
| 3 | Runtime inference error |
| 4 | Config error — feature schema version mismatch or empty label mapping |

---

## Example Outputs

The following are real outputs from the 20-epoch toy model trained on `examples/training_traces.json`.
With 12 training traces the model is illustrative only — use more data for meaningful predictions.

### predict

```bash
dtgnn predict --input examples/trace.json --artifacts artifacts/example/
```

```json
{
  "trace_id": "trace-001",
  "task": "next_decision_prediction",
  "model_version": "0.1.0",
  "predictions": [
    { "label": "approve",  "score": 0.376913 },
    { "label": "reject",   "score": 0.313680 },
    { "label": "escalate", "score": 0.309407 }
  ]
}
```

Predictions are sorted by score descending. Scores sum to 1.0.
Labels come from the `label_mapping.json` built during training.

### embed

```bash
dtgnn embed --input examples/trace.json --artifacts artifacts/example/
```

```json
{
  "trace_id": "trace-001",
  "task": "trace_embedding",
  "embedding_dim": 128,
  "embedding": [0.0, 0.98405981, 0.72262502, 0.43556347, 0.07652489, 0.55861646, "...122 more"]
}
```

`embedding_dim` equals `hidden_dim` in the model config (default: 128).
The full embedding is a list of 128 floats suitable for downstream similarity search or clustering.

### detect-anomaly

```bash
dtgnn detect-anomaly --input examples/trace.json --artifacts artifacts/example/
```

```json
{
  "trace_id": "trace-001",
  "task": "anomaly_detection",
  "anomaly_score": 0.996174,
  "is_anomalous": true,
  "anomalous_nodes": [],
  "method": "normalized_entropy"
}
```

`anomaly_score` is the normalized Shannon entropy of the class probability distribution:
`H(p) / log(K)` ∈ [0, 1].

- Score 0.0 → model is highly confident → likely normal
- Score 1.0 → uniform distribution over all classes → maximally anomalous

Default threshold: 0.5. Override with `AnomalyScorer.from_artifacts(dir, threshold=0.7)`.

The high score above reflects an undertrained toy model. With real training data,
a well-fitted model will show low entropy on familiar traces and high entropy on out-of-distribution ones.

---

## Artifact Structure

`Trainer.save_artifacts(output_dir)` writes six files:

```
artifacts/example/
├── model.pt              # model weights (PyTorch state_dict)
├── model_config.json     # GraphSAGEConfig
├── training_config.json  # TrainingConfig (epochs, lr, batch_size, ...)
├── label_mapping.json    # {"approve": 0, "escalate": 1, "reject": 2}
├── metrics.json          # per-epoch training history
└── feature_info.json     # feature_schema_version, node_feature_dim, num_classes
```

**`model_config.json`** (default):

```json
{
  "in_channels": 13,
  "hidden_dim": 128,
  "num_layers": 2,
  "dropout": 0.2,
  "num_classes": 3,
  "pooling": "mean",
  "task": "next_decision"
}
```

**`feature_info.json`**:

```json
{
  "feature_schema_version": "0.1.0",
  "node_feature_dim": 13,
  "num_classes": 3,
  "label_mapping": {"approve": 0, "escalate": 1, "reject": 2}
}
```

Artifacts are self-contained and portable. Copy the directory anywhere and
run `dtgnn predict`. If `feature_schema_version` changes across library
versions, inference will raise a `ConfigError` before making a silent bad prediction.

---

## Python API

### Training

```python
import json
from dtgnn_core.training import TraceGraphDataset, TrainingConfig, Trainer, split_traces

raw_traces = json.loads(open("data/traces.json").read())
train, val, test = split_traces(raw_traces, train_ratio=0.7, val_ratio=0.15, seed=42)

cfg = TrainingConfig(epochs=30, batch_size=16, seed=42)
train_ds = TraceGraphDataset(train)
val_ds   = TraceGraphDataset(val, label_mapping=train_ds.label_mapping)

trainer = Trainer(cfg, train_ds, val_dataset=val_ds)
trainer.fit()
trainer.save_artifacts("artifacts/my-model/")
```

### Inference

```python
from dtgnn_core.inference import DecisionPredictor, TraceEmbedder, AnomalyScorer

# Load once, call many times
predictor = DecisionPredictor.from_artifacts("artifacts/my-model/")
embedder  = TraceEmbedder.from_artifacts("artifacts/my-model/")
scorer    = AnomalyScorer.from_artifacts("artifacts/my-model/", threshold=0.6)

result    = predictor.predict_next_decision(raw_trace)
embedding = embedder.embed_trace(raw_trace)
anomaly   = scorer.score_anomaly(raw_trace)
```

### Error handling

```python
from dtgnn_core.inference import ModelLoadError, ConfigError
from dtgnn_core.ingest.validator import TraceValidationError

try:
    predictor = DecisionPredictor.from_artifacts("artifacts/my-model/")
    result = predictor.predict_next_decision(raw_trace)
except ModelLoadError as e:
    print(f"Artifact missing or corrupt: {e}")
except ConfigError as e:
    print(f"Schema version mismatch — re-train: {e}")
except TraceValidationError as e:
    print(f"Invalid trace: {e}")
```

### Trace format

```json
{
  "trace_id": "t-001",
  "domain": "call_center",
  "events": [
    {
      "event_id": "e1",
      "sequence_no": 1,
      "type": "event",
      "timestamp": "2026-04-20T09:00:00Z",
      "actor": "system",
      "payload": {"content": "Customer complaint received"}
    },
    {
      "event_id": "e2",
      "sequence_no": 2,
      "type": "signal",
      "timestamp": "2026-04-20T09:00:02Z",
      "actor": "llm-v1",
      "payload": {"confidence": 0.91}
    }
  ]
}
```

Valid event types: `event`, `signal`, `decision`, `boundary`, `human`, `action`, `outcome`, `context`.

Required per-event fields: `event_id`, `sequence_no`, `type`, `timestamp`, `payload`.

---

## Graph Construction

Three edge modes are available via `TraceGraphBuilder(mode=...)`:

| Mode | Edges produced |
|---|---|
| `strict` | Sequential `follows` edges only |
| `lenient` | `follows` + adjacent semantic edges |
| `semantic_enriched` *(default)* | `follows` + all-pairs semantic edges |

Semantic edge types: `interpreted_as`, `leads_to`, `constrained_by`, `reviewed_by`, `executed_as`, `results_in`, `context_for`.

Partial trace support: pass `cutoff_sequence_no` or `target_event_id` to build graphs
up to a specific point in the trace.

---

## Node Feature Layout

Each node is encoded into a 13-dimensional float vector (with default `FeatureEncoder`):

| Index | Feature |
|---|---|
| 0 | `node_type_idx` (alphabetical index of event type) |
| 1 | `sequence_no` |
| 2 | `timestamp_offset_sec` (from first node) |
| 3–7 | numeric payload values: `confidence`, `risk_score`, `priority_score`, `cost`, `duration_sec` |
| 8–12 | missing flags (1.0 = field absent, 0.0 = present) |

Text embedding dimensions are appended when a `TextEncoder` is provided (off by default).

---

## Roadmap

### v0.1 (current)

- GraphSAGE baseline (2-layer, mean pooling)
- Next-decision classification
- `predict` / `embed` / `detect-anomaly` inference
- CLI with structured exit codes
- Reproducible artifacts

### v0.2 (planned)

**GAT architecture**
Graph Attention Network encoder as an alternative to GraphSAGE, with per-edge attention weights exposed in `ModelOutput`. Enables attention-based node importance scoring without a separate explainability step.

**Explainability**
GNNExplainer integration: `DecisionPredictor.explain(raw_trace)` returns per-node and per-edge attribution scores alongside the prediction.

**Viewer export helper**
`export_for_viewer(canonical_trace, prediction)` serializes a trace graph + prediction result into a JSON format compatible with the decision-trace-viewer frontend.

---

## Testing

```bash
# All tests (430 total as of v0.1)
pytest tests/

# Unit tests only
pytest tests/unit/

# Integration tests (CLI)
pytest tests/integration/

# With coverage
pytest tests/ --cov=dtgnn_core --cov-report=term-missing
```

---

## Related Projects

- [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) — graph neural network framework used for graph construction and model layers
- [decision-trace-viewer](https://github.com/your-org/decision-trace-viewer) — (planned) frontend for visualizing trace graphs and predictions

---

## License

MIT

## Learn More

For more details, please refer to the blog:
https://deus-ex-machina-ism.com/en/decision-trace-ledger-gnn-decision-learning/
