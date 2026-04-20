from dtgnn_core.ingest.adapters import load_trace


class LedgerAdapter:
    def load_trace_export(self, path: str) -> dict:
        return load_trace(path)
