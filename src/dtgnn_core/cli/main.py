"""dtgnn CLI — predict, embed, detect-anomaly commands."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Exit codes  (section 15.2)
# ---------------------------------------------------------------------------
EXIT_SUCCESS = 0
EXIT_VALIDATION_ERROR = 1   # invalid trace (schema / JSON parse)
EXIT_MODEL_LOAD_ERROR = 2   # missing or corrupt artifact files
EXIT_RUNTIME_ERROR = 3      # unexpected inference failure
EXIT_CONFIG_ERROR = 4       # schema version mismatch / empty label mapping


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _read_input(path: str) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _write_output(result: dict[str, Any], output_path: str | None) -> None:
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

def _cmd_predict(args: argparse.Namespace) -> int:
    from dtgnn_core.inference.predictor import (
        ConfigError,
        DecisionPredictor,
        ModelLoadError,
    )
    from dtgnn_core.ingest.validator import TraceValidationError

    try:
        raw = _read_input(args.input)
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"[error] Cannot read input file: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR

    try:
        predictor = DecisionPredictor.from_artifacts(args.artifacts)
    except ModelLoadError as exc:
        print(f"[error] Model loading failed: {exc}", file=sys.stderr)
        return EXIT_MODEL_LOAD_ERROR
    except ConfigError as exc:
        print(f"[error] Config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    try:
        result = predictor.predict_next_decision(raw)
    except TraceValidationError as exc:
        print(f"[error] Invalid trace: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[error] Inference failed: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    _write_output(result, getattr(args, "output", None))
    return EXIT_SUCCESS


def _cmd_embed(args: argparse.Namespace) -> int:
    from dtgnn_core.inference.embedder import TraceEmbedder
    from dtgnn_core.inference.predictor import ConfigError, ModelLoadError
    from dtgnn_core.ingest.validator import TraceValidationError

    try:
        raw = _read_input(args.input)
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"[error] Cannot read input file: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR

    try:
        embedder = TraceEmbedder.from_artifacts(args.artifacts)
    except ModelLoadError as exc:
        print(f"[error] Model loading failed: {exc}", file=sys.stderr)
        return EXIT_MODEL_LOAD_ERROR
    except ConfigError as exc:
        print(f"[error] Config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    try:
        result = embedder.embed_trace(raw)
    except TraceValidationError as exc:
        print(f"[error] Invalid trace: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[error] Inference failed: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    _write_output(result, getattr(args, "output", None))
    return EXIT_SUCCESS


def _cmd_detect_anomaly(args: argparse.Namespace) -> int:
    from dtgnn_core.inference.anomaly import AnomalyScorer
    from dtgnn_core.inference.predictor import ConfigError, ModelLoadError
    from dtgnn_core.ingest.validator import TraceValidationError

    try:
        raw = _read_input(args.input)
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"[error] Cannot read input file: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR

    try:
        scorer = AnomalyScorer.from_artifacts(args.artifacts)
    except ModelLoadError as exc:
        print(f"[error] Model loading failed: {exc}", file=sys.stderr)
        return EXIT_MODEL_LOAD_ERROR
    except ConfigError as exc:
        print(f"[error] Config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    try:
        result = scorer.score_anomaly(raw)
    except TraceValidationError as exc:
        print(f"[error] Invalid trace: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[error] Inference failed: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    _write_output(result, getattr(args, "output", None))
    return EXIT_SUCCESS


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dtgnn",
        description="decision-trace-gnn-core inference CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in [
        ("predict", "Predict next decision for a trace"),
        ("embed", "Embed a trace into a latent vector"),
        ("detect-anomaly", "Score how anomalous a trace is"),
    ]:
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--input", required=True, metavar="TRACE_JSON",
                         help="Path to input trace JSON file")
        cmd.add_argument("--artifacts", required=True, metavar="DIR",
                         help="Path to Trainer.save_artifacts() output directory")
        cmd.add_argument("--output", default=None, metavar="OUT_JSON",
                         help="Optional path to write JSON result (also printed to stdout)")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "predict":
        return _cmd_predict(args)
    if args.command == "embed":
        return _cmd_embed(args)
    if args.command == "detect-anomaly":
        return _cmd_detect_anomaly(args)

    print(f"[error] Unknown command: {args.command}", file=sys.stderr)
    return EXIT_RUNTIME_ERROR


if __name__ == "__main__":
    sys.exit(main())
