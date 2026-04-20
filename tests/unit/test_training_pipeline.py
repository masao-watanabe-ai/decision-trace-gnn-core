"""Unit tests for the Step 7 training pipeline."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch

from dtgnn_core.training.config import ModelRef, TrainingConfig
from dtgnn_core.training.dataset import (
    TraceGraphDataset,
    _extract_label_str,
    split_traces,
)
from dtgnn_core.training.metrics import accuracy, macro_f1, top_k_accuracy
from dtgnn_core.training.trainer import (
    Trainer,
    compute_class_weights,
    set_seed,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


def _load_traces() -> list[dict]:
    with open(FIXTURES_DIR / "training_traces.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def raw_traces():
    return _load_traces()


@pytest.fixture(scope="module")
def dataset(raw_traces):
    return TraceGraphDataset(raw_traces)


@pytest.fixture(scope="module")
def small_config():
    cfg = TrainingConfig(epochs=1, batch_size=4)
    cfg.model.hidden_dim = 16
    cfg.model.num_layers = 1
    return cfg


# ---------------------------------------------------------------------------
# TrainingConfig
# ---------------------------------------------------------------------------

class TestTrainingConfig:
    def test_defaults(self):
        cfg = TrainingConfig()
        assert cfg.task == "next_decision"
        assert cfg.seed == 42
        assert cfg.batch_size == 16
        assert cfg.epochs == 20
        assert cfg.class_weighting is True
        assert isinstance(cfg.model, ModelRef)

    def test_model_ref_defaults(self):
        m = ModelRef()
        assert m.in_channels == 13
        assert m.hidden_dim == 128
        assert m.num_layers == 2
        assert m.num_classes == 2
        assert m.pooling == "mean"

    def test_to_dict_roundtrip(self):
        cfg = TrainingConfig(seed=7, epochs=5)
        d = cfg.to_dict()
        cfg2 = TrainingConfig.from_dict(d)
        assert cfg2.seed == 7
        assert cfg2.epochs == 5
        assert cfg2.model.hidden_dim == cfg.model.hidden_dim

    def test_from_dict_ignores_unknown_keys(self):
        d = {"seed": 1, "unknown_key": "ignored", "model": {"hidden_dim": 64, "extra": "x"}}
        cfg = TrainingConfig.from_dict(d)
        assert cfg.seed == 1
        assert cfg.model.hidden_dim == 64

    def test_from_dict_missing_model(self):
        cfg = TrainingConfig.from_dict({"seed": 3})
        assert isinstance(cfg.model, ModelRef)

    def test_model_ref_type_field(self):
        m = ModelRef()
        assert m.type == "graphsage"


# ---------------------------------------------------------------------------
# _extract_label_str
# ---------------------------------------------------------------------------

class TestExtractLabelStr:
    def test_finds_decision_type(self):
        raw = {
            "trace_id": "x",
            "events": [
                {"type": "event", "payload": {}},
                {"type": "decision", "payload": {"decision_type": "approve"}},
            ],
        }
        assert _extract_label_str(raw) == "approve"

    def test_no_decision_event_returns_none(self):
        raw = {"trace_id": "x", "events": [{"type": "event", "payload": {}}]}
        assert _extract_label_str(raw) is None

    def test_decision_without_decision_type_returns_none(self):
        raw = {"trace_id": "x", "events": [{"type": "decision", "payload": {}}]}
        assert _extract_label_str(raw) is None

    def test_first_decision_wins(self):
        raw = {
            "trace_id": "x",
            "events": [
                {"type": "decision", "payload": {"decision_type": "A"}},
                {"type": "decision", "payload": {"decision_type": "B"}},
            ],
        }
        assert _extract_label_str(raw) == "A"

    def test_non_string_decision_type_is_cast(self):
        raw = {"trace_id": "x", "events": [{"type": "decision", "payload": {"decision_type": 42}}]}
        assert _extract_label_str(raw) == "42"


# ---------------------------------------------------------------------------
# TraceGraphDataset
# ---------------------------------------------------------------------------

class TestTraceGraphDataset:
    def test_len_matches_valid_traces(self, raw_traces, dataset):
        assert len(dataset) == len(raw_traces)

    def test_label_mapping_is_sorted(self, dataset):
        labels = list(dataset.label_mapping.keys())
        assert labels == sorted(labels)

    def test_label_mapping_contains_both_classes(self, dataset):
        assert "approve" in dataset.label_mapping
        assert "reject" in dataset.label_mapping

    def test_label_indices_are_unique(self, dataset):
        indices = list(dataset.label_mapping.values())
        assert len(indices) == len(set(indices))

    def test_data_have_y_labels(self, dataset):
        for data in dataset:
            assert data.y is not None

    def test_y_labels_are_integers_in_range(self, dataset):
        for data in dataset:
            y = int(data.y.flatten()[0].item())
            assert 0 <= y < dataset.num_classes

    def test_data_have_node_features(self, dataset):
        for data in dataset:
            assert data.x is not None
            assert data.x.ndim == 2

    def test_num_classes(self, dataset):
        assert dataset.num_classes == 2

    def test_class_counts_sum_to_total(self, dataset):
        counts = dataset.class_counts()
        assert sum(counts.values()) == len(dataset)

    def test_class_counts_balanced(self, dataset):
        counts = dataset.class_counts()
        assert counts[0] == counts[1]

    def test_getitem(self, dataset):
        data = dataset[0]
        assert data.x is not None

    def test_iter(self, dataset):
        items = list(dataset)
        assert len(items) == len(dataset)

    def test_to_list(self, dataset):
        lst = dataset.to_list()
        assert isinstance(lst, list)
        assert len(lst) == len(dataset)

    def test_custom_label_mapping(self, raw_traces):
        custom_map = {"approve": 1, "reject": 0}
        ds = TraceGraphDataset(raw_traces, label_mapping=custom_map)
        assert ds.label_mapping == custom_map

    def test_skipped_zero_for_valid_traces(self, dataset):
        assert dataset.skipped == 0

    def test_feature_dim_consistent(self, dataset):
        dims = {data.x.size(1) for data in dataset}
        assert len(dims) == 1, "All graphs should have the same node feature dim"


# ---------------------------------------------------------------------------
# split_traces
# ---------------------------------------------------------------------------

class TestSplitTraces:
    def test_lengths_sum_to_total(self, raw_traces):
        train, val, test = split_traces(raw_traces)
        assert len(train) + len(val) + len(test) == len(raw_traces)

    def test_default_ratios_are_respected(self, raw_traces):
        n = len(raw_traces)
        train, val, test = split_traces(raw_traces)
        assert len(train) == int(n * 0.7)
        assert len(val) == int(n * 0.15)

    def test_reproducible_with_same_seed(self, raw_traces):
        t1, v1, te1 = split_traces(raw_traces, seed=0)
        t2, v2, te2 = split_traces(raw_traces, seed=0)
        ids1 = [t["trace_id"] for t in t1]
        ids2 = [t["trace_id"] for t in t2]
        assert ids1 == ids2

    def test_different_seeds_produce_different_splits(self, raw_traces):
        t1, _, _ = split_traces(raw_traces, seed=0)
        t2, _, _ = split_traces(raw_traces, seed=99)
        ids1 = [t["trace_id"] for t in t1]
        ids2 = [t["trace_id"] for t in t2]
        assert ids1 != ids2

    def test_no_overlap_between_splits(self, raw_traces):
        train, val, test = split_traces(raw_traces)
        train_ids = {t["trace_id"] for t in train}
        val_ids = {t["trace_id"] for t in val}
        test_ids = {t["trace_id"] for t in test}
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

    def test_invalid_ratios_raise(self, raw_traces):
        with pytest.raises(ValueError):
            split_traces(raw_traces, train_ratio=0.9, val_ratio=0.2)

    def test_custom_ratio(self, raw_traces):
        train, val, test = split_traces(raw_traces, train_ratio=0.5, val_ratio=0.25)
        assert len(train) + len(val) + len(test) == len(raw_traces)

    def test_original_list_not_mutated(self, raw_traces):
        original_ids = [t["trace_id"] for t in raw_traces]
        split_traces(raw_traces, seed=1)
        assert [t["trace_id"] for t in raw_traces] == original_ids


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestAccuracy:
    def test_all_correct(self):
        preds = torch.tensor([0, 1, 2])
        labels = torch.tensor([0, 1, 2])
        assert accuracy(preds, labels) == pytest.approx(1.0)

    def test_all_wrong(self):
        preds = torch.tensor([1, 0, 0])
        labels = torch.tensor([0, 1, 1])
        assert accuracy(preds, labels) == pytest.approx(0.0)

    def test_half_correct(self):
        preds = torch.tensor([0, 1, 1, 0])
        labels = torch.tensor([0, 1, 0, 1])
        assert accuracy(preds, labels) == pytest.approx(0.5)

    def test_empty_returns_zero(self):
        assert accuracy(torch.tensor([]), torch.tensor([])) == 0.0


class TestMacroF1:
    def test_perfect_binary(self):
        preds = torch.tensor([0, 1, 0, 1])
        labels = torch.tensor([0, 1, 0, 1])
        assert macro_f1(preds, labels, 2) == pytest.approx(1.0)

    def test_zero_when_empty(self):
        assert macro_f1(torch.tensor([]), torch.tensor([]), 2) == 0.0

    def test_partial_correct(self):
        preds = torch.tensor([0, 0, 1, 1])
        labels = torch.tensor([0, 1, 0, 1])
        score = macro_f1(preds, labels, 2)
        assert 0.0 < score < 1.0

    def test_all_one_class_predicted(self):
        preds = torch.tensor([0, 0, 0, 0])
        labels = torch.tensor([0, 1, 0, 1])
        score = macro_f1(preds, labels, 2)
        assert 0.0 <= score <= 1.0

    def test_returns_float(self):
        preds = torch.tensor([0, 1])
        labels = torch.tensor([0, 1])
        assert isinstance(macro_f1(preds, labels, 2), float)


class TestTopKAccuracy:
    def test_top1_equals_accuracy(self):
        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        labels = torch.tensor([0, 1])
        assert top_k_accuracy(logits, labels, k=1) == pytest.approx(1.0)

    def test_top2_all_correct(self):
        logits = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 2.0]])
        labels = torch.tensor([0, 1])
        assert top_k_accuracy(logits, labels, k=2) == pytest.approx(1.0)

    def test_empty_returns_zero(self):
        assert top_k_accuracy(torch.zeros(0, 2), torch.tensor([]), k=1) == 0.0

    def test_k_larger_than_num_classes_clamped(self):
        logits = torch.tensor([[1.0, 0.0]])
        labels = torch.tensor([1])
        result = top_k_accuracy(logits, labels, k=10)
        assert 0.0 <= result <= 1.0

    def test_returns_float(self):
        logits = torch.tensor([[1.0, 0.0]])
        labels = torch.tensor([0])
        assert isinstance(top_k_accuracy(logits, labels, k=1), float)


# ---------------------------------------------------------------------------
# set_seed / compute_class_weights
# ---------------------------------------------------------------------------

class TestSetSeed:
    def test_reproducible_torch(self):
        set_seed(0)
        a = torch.randn(3)
        set_seed(0)
        b = torch.randn(3)
        assert torch.allclose(a, b)

    def test_different_seeds_differ(self):
        set_seed(0)
        a = torch.randn(5)
        set_seed(1)
        b = torch.randn(5)
        assert not torch.allclose(a, b)


class TestComputeClassWeights:
    def test_balanced_weights_are_equal(self, dataset):
        weights = compute_class_weights(dataset)
        assert weights.shape == (dataset.num_classes,)
        assert torch.allclose(weights[0], weights[1], atol=1e-5)

    def test_weights_are_positive(self, dataset):
        weights = compute_class_weights(dataset)
        assert (weights > 0).all()

    def test_weight_tensor_dtype(self, dataset):
        weights = compute_class_weights(dataset)
        assert weights.dtype == torch.float


# ---------------------------------------------------------------------------
# Trainer — 1-epoch smoke test
# ---------------------------------------------------------------------------

class TestTrainer:
    def test_train_one_epoch_returns_metrics(self, raw_traces, small_config):
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(small_config, ds)
        metrics = trainer.train_one_epoch()
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert "macro_f1" in metrics

    def test_loss_is_non_negative(self, raw_traces, small_config):
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(small_config, ds)
        metrics = trainer.train_one_epoch()
        assert metrics["loss"] >= 0.0

    def test_accuracy_in_range(self, raw_traces, small_config):
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(small_config, ds)
        metrics = trainer.train_one_epoch()
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_evaluate_without_val_returns_zeros(self, raw_traces, small_config):
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(small_config, ds)
        metrics = trainer.evaluate()
        assert metrics["loss"] == 0.0

    def test_evaluate_with_val_dataset(self, raw_traces, small_config):
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(small_config, ds, val_dataset=ds)
        trainer.train_one_epoch()
        metrics = trainer.evaluate()
        assert "accuracy" in metrics

    def test_fit_returns_history(self, raw_traces, small_config):
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(small_config, ds)
        history = trainer.fit()
        assert len(history) == small_config.epochs
        assert history[0]["epoch"] == 1

    def test_fit_history_has_train_val_keys(self, raw_traces, small_config):
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(small_config, ds)
        history = trainer.fit()
        for record in history:
            assert "train" in record
            assert "val" in record

    def test_class_weighting_disabled(self, raw_traces):
        cfg = TrainingConfig(epochs=1, batch_size=4, class_weighting=False)
        cfg.model.hidden_dim = 16
        cfg.model.num_layers = 1
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(cfg, ds)
        metrics = trainer.train_one_epoch()
        assert metrics["loss"] >= 0.0


# ---------------------------------------------------------------------------
# save_artifacts
# ---------------------------------------------------------------------------

class TestSaveArtifacts:
    def _trainer(self, raw_traces, small_config):
        ds = TraceGraphDataset(raw_traces)
        trainer = Trainer(small_config, ds)
        trainer.fit()
        return trainer

    def test_all_files_created(self, raw_traces, small_config):
        trainer = self._trainer(raw_traces, small_config)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = trainer.save_artifacts(tmpdir)
            expected = {
                "model.pt",
                "model_config.json",
                "training_config.json",
                "label_mapping.json",
                "metrics.json",
                "feature_info.json",
            }
            assert set(paths.keys()) == expected
            for p in paths.values():
                assert p.exists()

    def test_model_pt_loadable(self, raw_traces, small_config):
        trainer = self._trainer(raw_traces, small_config)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = trainer.save_artifacts(tmpdir)
            state = torch.load(paths["model.pt"], weights_only=True)
            assert isinstance(state, dict)

    def test_label_mapping_json_correct(self, raw_traces, small_config):
        trainer = self._trainer(raw_traces, small_config)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = trainer.save_artifacts(tmpdir)
            with open(paths["label_mapping.json"]) as f:
                mapping = json.load(f)
            assert "approve" in mapping
            assert "reject" in mapping

    def test_metrics_json_has_epochs(self, raw_traces, small_config):
        trainer = self._trainer(raw_traces, small_config)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = trainer.save_artifacts(tmpdir)
            with open(paths["metrics.json"]) as f:
                history = json.load(f)
            assert len(history) == small_config.epochs

    def test_training_config_json_roundtrips(self, raw_traces, small_config):
        trainer = self._trainer(raw_traces, small_config)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = trainer.save_artifacts(tmpdir)
            with open(paths["training_config.json"]) as f:
                d = json.load(f)
            cfg2 = TrainingConfig.from_dict(d)
            assert cfg2.epochs == small_config.epochs

    def test_model_config_json_roundtrips(self, raw_traces, small_config):
        trainer = self._trainer(raw_traces, small_config)
        from dtgnn_core.models.graphsage import GraphSAGEConfig
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = trainer.save_artifacts(tmpdir)
            with open(paths["model_config.json"]) as f:
                d = json.load(f)
            cfg = GraphSAGEConfig.from_dict(d)
            assert cfg.hidden_dim == small_config.model.hidden_dim

    def test_feature_info_has_expected_keys(self, raw_traces, small_config):
        trainer = self._trainer(raw_traces, small_config)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = trainer.save_artifacts(tmpdir)
            with open(paths["feature_info.json"]) as f:
                info = json.load(f)
            assert "node_feature_dim" in info
            assert "num_classes" in info
            assert "label_mapping" in info

    def test_output_dir_created_if_absent(self, raw_traces, small_config):
        trainer = self._trainer(raw_traces, small_config)
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = Path(tmpdir) / "nested" / "output"
            trainer.save_artifacts(new_dir)
            assert new_dir.exists()
