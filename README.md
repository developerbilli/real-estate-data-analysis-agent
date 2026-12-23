# Real Estate Market Intelligence & Inventory Analysis Agent

A deterministic-first, verifiable multi-agent system for real estate inventory, pricing, benchmark, risk, autonomous data preparation, and shadow-mode adaptive intelligence (Phases 1–18).

## Installation

Choose an explicit installation profile so optional parsers are installed when needed:

```bash
# 1. Core application (CSV, XLSX, TXT, JSON, Argon2id auth, Flask/Gunicorn)
pip install -r requirements.txt

# 2. PDF / DOCX extraction profile (adds PyMuPDF and python-docx)
pip install -r requirements-docs.txt

# 3. OCR-enabled extraction profile (adds pytesseract + Pillow; requires system 'tesseract' binary)
pip install -r requirements-ocr.txt

# 4. Development & testing profile (adds pytest, bandit, pip-audit)
pip install -r requirements-dev.txt
python3 -m pytest -v
```

## Configuration

`APP_JWT_SECRET` is required at startup (no insecure default fallback). Set it in `.env` or your environment:

- `APP_JWT_SECRET`: Required signing secret for HMAC-SHA256 JWT authentication.
- `ENABLE_LIVE_LLM`: Optional boolean (`true`/`false`, default `false`) to enable live Ollama inference in `RealEstateWorkflowGraph` behind `llm_guard.py`.
- `REQUIRE_ARGON2`: Optional boolean (`true`/`false`, default `false`) to fail closed if `argon2-cffi` is not installed.
- `OLLAMA_MODEL`: Local LLM model name (default: `qwen2.5:7b`).
- `OLLAMA_URL`: Ollama API endpoint (default: `http://127.0.0.1:11434/api/generate`, or `http://ollama:11434/api/generate` in Docker Compose).

## Running the Web UI & CLI

```bash
python3 app.py
# Open http://127.0.0.1:5050
```

CLI entrypoint (uses the same `RealEstateWorkflowGraph` pipeline):

```bash
python3 main.py --question "Which areas have the highest property prices?"
```

Or with Docker Compose (includes Ollama + Gunicorn, non-root, read-only rootfs):

```bash
docker compose up --build
```

## Supported Input Formats
- **Structured ingestion (`ingestion/loader.py`, `/api/upload`):**
  - **CSV** (`.csv`, UTF-8 / Latin-1, up to 50 MB)
  - **Excel** (`.xlsx`, streamed via `openpyxl`; legacy `.xls` is rejected cleanly).
- **Unstructured extraction (`data_prep/unstructured_extractor.py`, `/api/upload`):**
  - `.txt`, `.json`, `.pdf` (requires optional `PyMuPDF`), `.docx` (requires optional `python-docx`).
  - Rule-based extraction with exact source-location provenance and an optional OCR hook (`use_ocr=False` by default for scanned PDFs/images).
  - Converted into versioned `.structured.csv` datasets registered in SQLite (`needs_human_review=True` when fields are missing or ambiguous).

## Architecture
- `ingestion/`: `DatasetLoader`, transactional SQLite `DatasetStorage` (owner-scoped, SHA-256 idempotent, versioned), `DatasetRegistry`, Pydantic `contracts.py`.
- `profiling/`: `SchemaProfiler`, `RealEstateValidator`, `DataQualityGate`, `DataCleaner`, `normalizers.py`.
- `data_prep/` (Phases 13–15):
  - `unstructured_extractor.py`: `extract_text_from_file()`, `extract_project_entities()` with field-level provenance.
  - `cleaning_pipeline.py`: 3-level `run_cleaning_pipeline()` (Level 1 auto normalization, Level 2 exact/conflicting duplicates, ambiguous dates, missing fields & IQR outlier flags, Level 3 quarantine for invalid/contradictory records) with SHA-256 `dataset_checksum`.
  - `feature_registry.py`: 8 registered features (`price_per_sqft`, `inventory_ratio`, `sold_units`, `inventory_pressure`, `price_segment`, `project_age_months`, `locality_price_deviation_pct`, `completion_risk_level`), `engineer_features()` with leak-free `reference_rows`, `validate_features()`, and `check_feature_leakage()`.
  - `eda_engine.py`: 6-category `run_automated_eda()` (data quality, univariate distributions, bivariate Pearson/Spearman/OLS slope/cross-tabs, consecutive-month MoM time series & velocity, geospatial rollups, IQR anomalies), `discover_relationships()`, `generate_eda_report()`, and `build_analysis_ready_dataset()`.
- `planning/`: `AnalyticalPlanner`, `IntentClassifier`, `PlanValidator`.
- `metrics/`: `MetricCalculator`, `METRIC_REGISTRY`, `inventory_metrics.py`, `pricing_metrics.py`, `sales_metrics.py`.
- `benchmarks/`: `BenchmarkRegistry`, `SourceValidator`, `BenchmarkComparator`, `governance.py` — wired into `RealEstateWorkflowGraph` (`state.benchmarks`) and Layer 3 verification (`benchmark_tier`).
- `risk/`: `RiskScorer` (single-locality concentration guard, resolved ISO `ref_date` in developer risk evidence), `anomaly_detection.py`, `RiskValidator`.
- `intelligence/`: `geospatial.py` (`haversine_km`), `forecasting.py` (`estimate_monthly_sales_velocity()` from dated transactions only + `forecast_inventory_depletion()` returning `insufficient_velocity_data` when history is absent), `executive_report.py`.
- `insights/`: `InsightAgent` (Ollama + deterministic fallback), `llm_guard.py` (structured `InsightOutput` + evidence-ID + numerical claim validation), `evidence_linker.py`, `RecommendationEngine`.
- `verification/`: `LayeredVerifier` (5 layers receiving `insight_texts` and `benchmark_tier`), `IndependentVerifier`, `CorrectionAgent`, `RetryManager`.
- `learning/` (Phases 16–18):
  - `decision_record.py`: immutable `LearningRecord` + append-only `feedback_events` SQLite store (`build_learning_dataset()`).
  - `policy_bandit.py`: tenant-scoped `BoundedPolicyLearner` (epsilon-greedy with propensity tracking) & validated `compute_composite_reward()` ($R = 0.30A + 0.20D + 0.20B + 0.15U + 0.15S$, hard safety gate `-1.0`).
  - `feedback_service.py`: `FeedbackLearningService` (accept/reject, analyst corrections, verification outcomes, delayed business outcomes, hard safety gate).
  - `offline_rl.py`: `build_historical_decision_dataset()`, `train_offline_policy()`, `evaluate_policy_offline()` (clipped IPS, SNIPS, Direct Method, ESS, safety gate), and SQLite `PolicyRegistry` (approval, promotion, rollback, audit log).
  - `adaptive_controller.py`: `AdaptivePolicyController` (defaults to **`mode="shadow"`** in `app.py` so live analyses automatically record learning data while executing safe deterministic baselines and logging shadow recommendations; drift monitoring & rollback).
- `hitl/` & `orchestration/`: SQLite `ApprovalManager` (version-, request-, action-, and requester-bound with separation of duties), `auth.py` (PBKDF2 + HMAC-SHA256 JWT), `security.py`, `RealEstateWorkflowGraph`, `DurableCheckpointer`, `ObservabilityCollector`.

## Key API Endpoints
- Auth: `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout` (SQLite `jti` revocation).
- Data & Analysis: `POST /api/upload` (`.csv`, `.xlsx`, `.txt`, `.json`, `.pdf`, `.docx`), `POST /api/analyze` (returns `recommendations` and `pending_approval_id`).
- Cleaning Fixes (Phase 14): `GET /api/datasets/<dataset_id>/cleaning-fixes`, `POST /api/datasets/<dataset_id>/cleaning-fixes/apply` (RBAC + separation of duties; produces a new dataset version and audit log).
- Approvals: `GET /api/approvals/<approval_id>`, `POST /api/approvals/<approval_id>/decide` (separation of duties enforced; resumes workflow on approval).
- Feedback & Learning (Phase 16): `POST /api/feedback/recommendations`, `POST /api/feedback/corrections`, `GET /api/feedback/dataset`.
- Policy Governance (Phase 18, `admin`/`approver` only): `GET /api/policies/<domain>/status`, `POST /api/policies/<domain>/promote`, `POST /api/policies/<domain>/rollback`, `POST /api/policies/<domain>/check-drift`.

## Known Limitations
- Default datasets in `data/` are synthetic for development/testing; upload real `.csv`/`.xlsx` files in the UI for live analysis.
- Password hashing uses **Argon2id** (`argon2-cffi==25.1.0` pinned in `requirements.txt`, `time_cost=3`, `memory_cost=65536` KiB, `parallelism=4`) with **PBKDF2-HMAC-SHA256 (600,000 iterations)** as the supported fallback when `argon2-cffi` is unavailable; legacy 100,000-iteration hashes are verified and automatically rehashed on successful login.
- Learned policies run in **`mode="shadow"`** by default in `app.py`; explicit approval and promotion (requiring disjoint out-of-sample evaluation, positive 95% CI lower bound, ESS/sample gates, and preserved dataset snapshot checksums) are required before switching to `active` mode.
- Live Ollama inference is not executed in CI; `RealEstateWorkflowGraph` defaults to `use_llm=False` unless `ENABLE_LIVE_LLM=true` is set.
- Unstructured extraction uses rule-based regex patterns with an optional OCR hook (`use_ocr=False` by default); `.pdf`/`.docx` extraction requires optional `PyMuPDF`/`python-docx` packages.
- Local workspace file `data/checkpoints/approvals.db` may require resetting if previously corrupted (`tests/test_flask_endpoints.py` writes to it directly, unlike isolated `tmp_path` tests).
