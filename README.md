# Real Estate Market Intelligence & Inventory Analysis Agent

A deterministic-first, verifiable multi-agent system for real estate inventory, pricing, benchmark, risk, and market-intelligence analysis.

## Installation

```bash
pip install -r requirements.txt
python3 -m pytest -v
```

## Running the Web UI

```bash
python3 app.py
# Open http://127.0.0.1:5050
```

Or with Docker Compose (includes Ollama + Gunicorn):

```bash
docker compose up --build
```

## Configuration
- `OLLAMA_MODEL`: Local LLM model name (default: `qwen2.5:7b`).
- `OLLAMA_URL`: Ollama API endpoint (default: `http://127.0.0.1:11434/api/generate`, or `http://ollama:11434/api/generate` in Docker Compose).

## Supported Input Formats
- **CSV** (`.csv`, UTF-8 / Latin-1, up to 50 MB)
- **Excel** (`.xlsx`, streamed via `openpyxl`, up to 200,000 rows and 100 columns; legacy `.xls` is rejected).

## Architecture
- `ingestion/`: `DatasetLoader`, `DatasetStorage` (owner-scoped, SHA-256 idempotent, read-only), `DatasetRegistry`, Pydantic `contracts.py`.
- `profiling/`: `SchemaProfiler`, `RealEstateValidator`, `DataQualityGate`, `DataCleaner`, `normalizers.py`.
- `planning/`: `AnalyticalPlanner`, `IntentClassifier`, `PlanValidator`.
- `metrics/`: `MetricCalculator`, `METRIC_REGISTRY`, `inventory_metrics.py`, `pricing_metrics.py`, `sales_metrics.py`.
- `benchmarks/`: `BenchmarkRegistry`, `SourceValidator`, `BenchmarkComparator`, `governance.py`.
- `risk/`: `RiskScorer`, `anomaly_detection.py`, `RiskValidator`.
- `insights/`: `InsightAgent` (Ollama + deterministic fallback), `llm_guard.py`, `evidence_linker.py`, `RecommendationEngine`.
- `verification/`: `LayeredVerifier` (5 layers), `IndependentVerifier`, `CorrectionAgent`, `RetryManager`.
- `hitl/` & `orchestration/`: `ApprovalManager` (durable), `security.py` (RBAC, path-traversal defense), `RealEstateWorkflowGraph`, `DurableCheckpointer`, `ObservabilityCollector`.

## Known Limitations
- Default datasets in `data/` are synthetic for development/testing; upload your own `.csv` in the UI for live data.
- `app.py` uses app-managed PBKDF2 + HMAC-SHA256 JWT authentication (`/api/auth/register`, `/api/auth/login`); for enterprise SSO/OIDC, front it with an external identity provider.
- Live Ollama model inference is not executed in CI; CI verifies the deterministic fallback and `llm_guard.py` validation.

