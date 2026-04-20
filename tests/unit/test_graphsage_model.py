"""Unit tests for GraphSAGE model, heads, and pooling."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
_ = pytest.importorskip("torch_geometric")

from torch_geometric.data import Batch, Data  # noqa: E402

from dtgnn_core.models.graphsage import (  # noqa: E402
    DecisionTraceGNN,
    GraphSAGEConfig,
    ModelOutput,
    _resolve_batch,
)
from dtgnn_core.models.heads import AnomalyHead, ClassificationHead, EmbeddingHead  # noqa: E402
from dtgnn_core.models.pooling import get_target_node_embedding, pool_graph  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IN_CH = 13   # FeatureEncoder default node_feature_dim
_HIDDEN = 64  # smaller hidden dim for faster tests
_CLASSES = 3


def _data(num_nodes: int = 4, in_channels: int = _IN_CH) -> Data:
    """Undirected chain graph: 0↔1↔2↔… ."""
    x = torch.randn(num_nodes, in_channels)
    if num_nodes > 1:
        fwd = list(range(num_nodes - 1))
        bwd = list(range(1, num_nodes))
        edge_index = torch.tensor([fwd + bwd, bwd + fwd], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, num_nodes=num_nodes)


def _model(**overrides) -> DecisionTraceGNN:
    defaults: dict = {"in_channels": _IN_CH, "hidden_dim": _HIDDEN, "num_classes": _CLASSES}
    defaults.update(overrides)
    return DecisionTraceGNN(GraphSAGEConfig(**defaults))


# ---------------------------------------------------------------------------
# GraphSAGEConfig
# ---------------------------------------------------------------------------

class TestGraphSAGEConfig:
    def test_default_hidden_dim(self) -> None:
        assert GraphSAGEConfig().hidden_dim == 128

    def test_default_num_layers(self) -> None:
        assert GraphSAGEConfig().num_layers == 2

    def test_default_dropout(self) -> None:
        assert GraphSAGEConfig().dropout == pytest.approx(0.2)

    def test_default_num_classes(self) -> None:
        assert GraphSAGEConfig().num_classes == 2

    def test_default_pooling(self) -> None:
        assert GraphSAGEConfig().pooling == "mean"

    def test_default_task(self) -> None:
        assert GraphSAGEConfig().task == "next_decision"

    def test_to_dict_has_all_keys(self) -> None:
        d = GraphSAGEConfig().to_dict()
        for key in ("in_channels", "hidden_dim", "num_layers", "dropout",
                    "num_classes", "pooling", "task"):
            assert key in d

    def test_to_dict_values(self) -> None:
        cfg = GraphSAGEConfig(hidden_dim=256, num_layers=3)
        d = cfg.to_dict()
        assert d["hidden_dim"] == 256
        assert d["num_layers"] == 3

    def test_from_dict_round_trip(self) -> None:
        cfg = GraphSAGEConfig(hidden_dim=64, num_classes=5, dropout=0.3)
        restored = GraphSAGEConfig.from_dict(cfg.to_dict())
        assert restored.hidden_dim == 64
        assert restored.num_classes == 5
        assert restored.dropout == pytest.approx(0.3)

    def test_from_dict_ignores_unknown_keys(self) -> None:
        d = GraphSAGEConfig().to_dict()
        d["future_key"] = "ignored"
        cfg = GraphSAGEConfig.from_dict(d)
        assert cfg.hidden_dim == 128

    def test_num_layers_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="num_layers"):
            DecisionTraceGNN(GraphSAGEConfig(num_layers=0))


# ---------------------------------------------------------------------------
# ModelOutput
# ---------------------------------------------------------------------------

class TestModelOutput:
    def _output(self, batch_size: int = 1, hidden: int = 64, num_classes: int = 3,
                 num_nodes: int = 4) -> ModelOutput:
        return ModelOutput(
            logits=torch.randn(batch_size, num_classes),
            embedding=torch.randn(batch_size, hidden),
            node_embeddings=torch.randn(num_nodes, hidden),
        )

    def test_probabilities_shape(self) -> None:
        out = self._output(batch_size=2, num_classes=3)
        assert out.probabilities().shape == (2, 3)

    def test_probabilities_sum_to_one(self) -> None:
        out = self._output(batch_size=4, num_classes=5)
        row_sums = out.probabilities().sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones(4), atol=1e-5)

    def test_probabilities_non_negative(self) -> None:
        out = self._output(batch_size=2)
        assert (out.probabilities() >= 0).all()


# ---------------------------------------------------------------------------
# DecisionTraceGNN — forward
# ---------------------------------------------------------------------------

class TestDecisionTraceGNNForward:
    def test_returns_model_output_instance(self) -> None:
        out = _model().forward(_data())
        assert isinstance(out, ModelOutput)

    def test_logits_shape_single_graph(self) -> None:
        out = _model().forward(_data(4))
        assert out.logits.shape == (1, _CLASSES)

    def test_embedding_shape_single_graph(self) -> None:
        out = _model().forward(_data(4))
        assert out.embedding.shape == (1, _HIDDEN)

    def test_node_embeddings_shape(self) -> None:
        out = _model().forward(_data(4))
        assert out.node_embeddings.shape == (4, _HIDDEN)

    def test_node_embeddings_count_matches_input(self) -> None:
        for n in (1, 3, 7):
            out = _model().forward(_data(n))
            assert out.node_embeddings.shape[0] == n

    def test_forward_is_deterministic_in_eval(self) -> None:
        model = _model()
        model.eval()
        d = _data(4)
        with torch.no_grad():
            o1 = model(d)
            o2 = model(d)
        assert torch.allclose(o1.logits, o2.logits)

    def test_get_config_returns_dict(self) -> None:
        model = _model(num_layers=3)
        cfg = model.get_config()
        assert isinstance(cfg, dict)
        assert cfg["num_layers"] == 3

    def test_get_config_round_trip(self) -> None:
        model = _model(hidden_dim=32, num_classes=4)
        cfg = model.get_config()
        restored = DecisionTraceGNN(GraphSAGEConfig.from_dict(cfg))
        restored_cfg = restored.get_config()
        assert restored_cfg["hidden_dim"] == 32
        assert restored_cfg["num_classes"] == 4


# ---------------------------------------------------------------------------
# Custom hyperparameters reflected in architecture
# ---------------------------------------------------------------------------

class TestHyperparameters:
    def test_custom_hidden_dim_in_output(self) -> None:
        model = _model(hidden_dim=32)
        out = model(_data(3))
        assert out.embedding.shape[-1] == 32

    def test_custom_num_classes_in_logits(self) -> None:
        model = _model(num_classes=7)
        out = model(_data(3))
        assert out.logits.shape[-1] == 7

    def test_num_layers_controls_conv_count(self) -> None:
        for n in (1, 2, 3, 4):
            model = _model(num_layers=n)
            assert len(model.convs) == n

    def test_custom_dropout_attribute(self) -> None:
        model = _model(dropout=0.5)
        assert model.dropout.p == pytest.approx(0.5)

    def test_max_pooling_mode(self) -> None:
        model = _model(pooling="max")
        out = model(_data(4))
        assert out.embedding.shape == (1, _HIDDEN)


# ---------------------------------------------------------------------------
# Batch input
# ---------------------------------------------------------------------------

class TestBatchInput:
    def test_batch_logits_shape(self) -> None:
        batch = Batch.from_data_list([_data(3), _data(2), _data(4)])
        out = _model().forward(batch)
        assert out.logits.shape == (3, _CLASSES)

    def test_batch_embedding_shape(self) -> None:
        batch = Batch.from_data_list([_data(3), _data(2)])
        out = _model().forward(batch)
        assert out.embedding.shape == (2, _HIDDEN)

    def test_batch_node_embeddings_total_nodes(self) -> None:
        d1, d2 = _data(3), _data(4)
        batch = Batch.from_data_list([d1, d2])
        out = _model().forward(batch)
        assert out.node_embeddings.shape[0] == 7

    def test_single_item_batch(self) -> None:
        batch = Batch.from_data_list([_data(3)])
        out = _model().forward(batch)
        assert out.logits.shape == (1, _CLASSES)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_node_graph(self) -> None:
        out = _model().forward(_data(num_nodes=1))
        assert out.logits.shape == (1, _CLASSES)

    def test_no_edges_graph(self) -> None:
        d = Data(x=torch.randn(3, _IN_CH),
                 edge_index=torch.zeros((2, 0), dtype=torch.long),
                 num_nodes=3)
        out = _model().forward(d)
        assert out.logits.shape == (1, _CLASSES)

    def test_large_graph(self) -> None:
        out = _model().forward(_data(num_nodes=50))
        assert out.logits.shape == (1, _CLASSES)
        assert out.node_embeddings.shape == (50, _HIDDEN)

    def test_no_batch_attribute(self) -> None:
        d = _data(4)
        assert getattr(d, "batch", None) is None
        out = _model().forward(d)
        assert out.embedding.shape == (1, _HIDDEN)


# ---------------------------------------------------------------------------
# encode() — node embeddings only
# ---------------------------------------------------------------------------

class TestEncodeMethod:
    def test_encode_shape(self) -> None:
        model = _model()
        emb = model.encode(_data(4))
        assert emb.shape == (4, _HIDDEN)

    def test_encode_detachable(self) -> None:
        model = _model()
        emb = model.encode(_data(3))
        _ = emb.detach()  # no error

    def test_encode_no_grad_possible(self) -> None:
        model = _model()
        model.eval()
        with torch.no_grad():
            emb = model.encode(_data(3))
        assert emb.shape == (3, _HIDDEN)


# ---------------------------------------------------------------------------
# ClassificationHead
# ---------------------------------------------------------------------------

class TestClassificationHead:
    def test_output_shape(self) -> None:
        head = ClassificationHead(in_dim=64, num_classes=5)
        x = torch.randn(3, 64)
        assert head(x).shape == (3, 5)

    def test_single_sample(self) -> None:
        head = ClassificationHead(in_dim=32, num_classes=2)
        assert head(torch.randn(1, 32)).shape == (1, 2)

    def test_is_nn_module(self) -> None:
        assert isinstance(ClassificationHead(64, 3), torch.nn.Module)


# ---------------------------------------------------------------------------
# EmbeddingHead
# ---------------------------------------------------------------------------

class TestEmbeddingHead:
    def test_output_shape(self) -> None:
        head = EmbeddingHead(in_dim=128, embed_dim=32)
        assert head(torch.randn(4, 128)).shape == (4, 32)

    def test_default_embed_dim(self) -> None:
        head = EmbeddingHead(in_dim=64)
        assert head(torch.randn(2, 64)).shape == (2, 64)

    def test_is_nn_module(self) -> None:
        assert isinstance(EmbeddingHead(64), torch.nn.Module)


# ---------------------------------------------------------------------------
# AnomalyHead
# ---------------------------------------------------------------------------

class TestAnomalyHead:
    def test_output_shape(self) -> None:
        head = AnomalyHead(in_dim=64)
        assert head(torch.randn(3, 64)).shape == (3, 1)

    def test_output_in_zero_one(self) -> None:
        head = AnomalyHead(in_dim=64)
        out = head(torch.randn(10, 64))
        assert (out >= 0).all() and (out <= 1).all()

    def test_is_nn_module(self) -> None:
        assert isinstance(AnomalyHead(64), torch.nn.Module)


# ---------------------------------------------------------------------------
# pool_graph
# ---------------------------------------------------------------------------

class TestPoolGraph:
    def _emb(self, num_nodes: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        emb = torch.randn(num_nodes, _HIDDEN)
        batch = torch.zeros(num_nodes, dtype=torch.long)
        return emb, batch

    def test_mean_shape(self) -> None:
        emb, batch = self._emb(4)
        out = pool_graph(emb, batch, method="mean")
        assert out.shape == (1, _HIDDEN)

    def test_max_shape(self) -> None:
        emb, batch = self._emb(4)
        out = pool_graph(emb, batch, method="max")
        assert out.shape == (1, _HIDDEN)

    def test_mean_two_graphs(self) -> None:
        emb = torch.randn(6, _HIDDEN)
        batch = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
        out = pool_graph(emb, batch, method="mean")
        assert out.shape == (2, _HIDDEN)

    def test_unknown_method_raises(self) -> None:
        emb, batch = self._emb()
        with pytest.raises(ValueError, match="Unknown pooling method"):
            pool_graph(emb, batch, method="sum")

    def test_mean_value_correct(self) -> None:
        emb = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        batch = torch.zeros(2, dtype=torch.long)
        out = pool_graph(emb, batch, method="mean")
        assert torch.allclose(out, torch.tensor([[2.0, 3.0]]))


# ---------------------------------------------------------------------------
# get_target_node_embedding
# ---------------------------------------------------------------------------

class TestGetTargetNodeEmbedding:
    def test_selects_target_type_nodes(self) -> None:
        emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
        batch = torch.zeros(3, dtype=torch.long)
        node_types = ["event", "decision", "event"]
        out = get_target_node_embedding(emb, batch, node_types, "decision")
        assert torch.allclose(out, torch.tensor([[0.0, 1.0]]))

    def test_falls_back_to_mean_when_no_target(self) -> None:
        emb = torch.randn(3, 4)
        batch = torch.zeros(3, dtype=torch.long)
        node_types = ["event", "signal", "event"]
        out = get_target_node_embedding(emb, batch, node_types, "decision")
        expected = emb.mean(dim=0, keepdim=True)
        assert torch.allclose(out, expected)

    def test_output_shape(self) -> None:
        emb = torch.randn(5, _HIDDEN)
        batch = torch.zeros(5, dtype=torch.long)
        node_types = ["context", "decision", "event", "decision", "signal"]
        out = get_target_node_embedding(emb, batch, node_types, "decision")
        assert out.shape == (1, _HIDDEN)


# ---------------------------------------------------------------------------
# Full pipeline integration
# ---------------------------------------------------------------------------

class TestFullPipelineIntegration:
    """raw dict → normalizer → builder → adapter → model."""

    def _build_pyg_data(self) -> Data:
        from dtgnn_core.features.encoder import FeatureEncoder
        from dtgnn_core.graph.builder import TraceGraphBuilder
        from dtgnn_core.graph.pyg_adapter import PyGAdapter
        from dtgnn_core.ingest.normalizer import TraceNormalizer

        raw = {
            "trace_id": "t1",
            "events": [
                {"event_id": "e1", "sequence_no": 1, "type": "event",
                 "timestamp": "2026-04-20T09:00:00Z",
                 "payload": {"confidence": 0.9}},
                {"event_id": "e2", "sequence_no": 2, "type": "signal",
                 "timestamp": "2026-04-20T09:00:02Z", "payload": {}},
                {"event_id": "e3", "sequence_no": 3, "type": "decision",
                 "timestamp": "2026-04-20T09:00:05Z",
                 "payload": {"risk_score": 0.3}},
            ],
        }
        ct = TraceNormalizer().normalize(raw)
        ct = TraceGraphBuilder(mode="lenient").build(ct)
        enc = FeatureEncoder()
        return PyGAdapter(encoder=enc).to_data(ct)

    def test_model_accepts_encoder_output(self) -> None:
        data = self._build_pyg_data()
        enc_dim = data.x.shape[1]
        model = DecisionTraceGNN(GraphSAGEConfig(
            in_channels=enc_dim, hidden_dim=_HIDDEN, num_classes=2
        ))
        out = model(data)
        assert out.logits.shape == (1, 2)

    def test_node_embedding_accessible(self) -> None:
        data = self._build_pyg_data()
        enc_dim = data.x.shape[1]
        model = DecisionTraceGNN(GraphSAGEConfig(
            in_channels=enc_dim, hidden_dim=_HIDDEN, num_classes=2
        ))
        out = model(data)
        assert out.node_embeddings.shape == (data.num_nodes, _HIDDEN)

    def test_probabilities_sum_to_one(self) -> None:
        data = self._build_pyg_data()
        enc_dim = data.x.shape[1]
        model = DecisionTraceGNN(GraphSAGEConfig(
            in_channels=enc_dim, hidden_dim=_HIDDEN, num_classes=3
        ))
        model.eval()
        with torch.no_grad():
            out = model(data)
        row_sum = out.probabilities().sum(dim=-1)
        assert torch.allclose(row_sum, torch.ones(1), atol=1e-5)
