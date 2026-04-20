PYTHON     ?= python
DATA       := examples/training_traces.json
TRACE      := examples/trace.json
ARTIFACTS  := artifacts/example

.PHONY: help train-example predict-example embed-example anomaly-example \
        test test-unit test-integration clean-artifacts

# ─────────────────────────────────────────────
#  Help
# ─────────────────────────────────────────────

help:
	@echo "decision-trace-gnn-core — example targets"
	@echo ""
	@echo "  make train-example      Train model on examples/training_traces.json"
	@echo "  make predict-example    Predict next decision for examples/trace.json"
	@echo "  make embed-example      Embed examples/trace.json into a latent vector"
	@echo "  make anomaly-example    Score examples/trace.json for anomaly"
	@echo ""
	@echo "  make test               Run all tests"
	@echo "  make test-unit          Run unit tests only"
	@echo "  make test-integration   Run integration (CLI) tests only"
	@echo "  make clean-artifacts    Remove generated artifacts/"
	@echo ""
	@echo "Run 'make train-example' first — inference targets require artifacts/."
	@echo ""
	@echo "Override PYTHON to use a specific interpreter:"
	@echo "  PYTHON='PYENV_VERSION=3.11.9 python' make train-example"

# ─────────────────────────────────────────────
#  Example pipeline
# ─────────────────────────────────────────────

train-example:
	$(PYTHON) examples/train_example.py \
		--data    $(DATA)      \
		--output  $(ARTIFACTS) \
		--epochs  20

predict-example: _require-artifacts
	$(PYTHON) -m dtgnn_core.cli.main predict \
		--input     $(TRACE)     \
		--artifacts $(ARTIFACTS)

embed-example: _require-artifacts
	$(PYTHON) -m dtgnn_core.cli.main embed \
		--input     $(TRACE)     \
		--artifacts $(ARTIFACTS)

anomaly-example: _require-artifacts
	$(PYTHON) -m dtgnn_core.cli.main detect-anomaly \
		--input     $(TRACE)     \
		--artifacts $(ARTIFACTS)

# ─────────────────────────────────────────────
#  Tests
# ─────────────────────────────────────────────

test:
	$(PYTHON) -m pytest tests/ -q

test-unit:
	$(PYTHON) -m pytest tests/unit/ -q

test-integration:
	$(PYTHON) -m pytest tests/integration/ -q

# ─────────────────────────────────────────────
#  Cleanup
# ─────────────────────────────────────────────

clean-artifacts:
	rm -rf artifacts/

# ─────────────────────────────────────────────
#  Internal
# ─────────────────────────────────────────────

_require-artifacts:
	@test -f $(ARTIFACTS)/model.pt || \
		{ echo ""; echo "  ERROR: $(ARTIFACTS)/model.pt not found."; \
		  echo "  Run 'make train-example' first."; echo ""; exit 1; }
