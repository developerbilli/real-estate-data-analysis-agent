# Real Estate Market Intelligence & Inventory Analysis Agent — Project Summary Report

**Date:** December 23, 2026  
**Repository:** `developerbilli/real-estate-data-analysis-agent` (branches `security-hardening` & `main`)  
**Verification Status:** `126 passed in 6.29s` isolated tests (`python3 -m pytest --ignore=tests/test_flask_endpoints.py -q`). Note: the 5 tests in `tests/test_flask_endpoints.py` currently fail locally due to a pre-existing corrupted `data/checkpoints/approvals.db` file (`database disk image is malformed`).

---

## 1. What We Created

We built an end-to-end **Real Estate Market Intelligence & Inventory Analysis Agent** spanning Phases 1–18, centered on a single canonical `RealEstateWorkflowGraph` shared by both the CLI (`main.py`) and Flask web app (`app.py`):

- **Ingestion & Data Contracts (`ingestion/`, `profiling/`)**:
  - `DatasetLoader` (`.csv` and `.xlsx`, rejecting legacy `.xls`), Pydantic `UnitRecordContract` / `ProjectRecordContract` / `TransactionRecordContract`, transactional SQLite `DatasetStorage` (SHA-256 checksums, versioning, owner isolation), `SchemaProfiler`, and `DataQualityGate`.
- **Autonomous Data Preparation (`data_prep/`, Phases 13–15)**:
  - **Phase 13** (`unstructured_extractor.py`): `.txt`, `.json`, `.pdf` (optional `PyMuPDF`), and `.docx` (optional `python-docx`) extraction returning `ExtractedProjectRecord` with field-level provenance and confidence.
  - **Phase 14** (`cleaning_pipeline.py`): 3-level `run_cleaning_pipeline()` — Level 1 auto normalization (status, property type, locality via `normalize_locality`, INR price, area), Level 2 suggestions (exact vs. conflicting duplicates, ambiguous slash dates, missing fields, IQR price outliers), Level 3 quarantine (unparseable/non-positive/non-finite values, `available_units > total_units`) — with SHA-256 `dataset_checksum`.
  - **Phase 15** (`feature_registry.py`, `eda_engine.py`): 8-feature `FEATURE_REGISTRY` (`price_per_sqft`, `inventory_ratio`, `sold_units`, `inventory_pressure`, `price_segment`, `project_age_months`, `locality_price_deviation_pct`, `completion_risk_level`), leak-free `reference_rows`, `validate_features()`, `check_feature_leakage()` (direct, formula, proxy correlation, temporal overlap), statistical 6-category EDA (Pearson/Spearman/OLS slope, cross-tabs, consecutive-month MoM & velocity, locality psf, IQR anomalies), `generate_eda_report()`, and `build_analysis_ready_dataset()`.
- **Deterministic Metrics, Benchmarks, Risk & Forecasting (`planning/`, `metrics/`, `benchmarks/`, `risk/`, `intelligence/`)**:
  - Plan-driven `MetricCalculator` with row-filter vs. period-parameter separation and reconciliation checks.
  - `BenchmarkRegistry` + `BenchmarkComparator` integrated directly into `RealEstateWorkflowGraph` (`state.benchmarks`) and Layer 3 verification (`benchmark_tier`).
  - Fixed `RiskScorer` semantics (unit-level locality resolution when `project_rows` is omitted, single-locality concentration guard, resolved ISO `ref_date` in developer-delay evidence).
  - Honest forecasting (`estimate_monthly_sales_velocity()` from dated sold/transaction records only; `forecast_inventory_depletion()` returns `insufficient_velocity_data` when history is absent rather than fabricating velocity from cumulative `sold_units`).
- **Insights, Recommendations & Verification (`insights/`, `verification/`)**:
  - `InsightAgent` (Ollama + deterministic fallback), `RecommendationEngine` (returned by `/api/analyze` and rendered with evidence in `templates/index.html`), `llm_guard.py` (structured `InsightOutput`, evidence-ID checks, numerical claim validation), and 5-layer `LayeredVerifier` receiving `insight_texts` and `benchmark_tier`.
- **Feedback, Offline RL & Adaptive Intelligence (`learning/`, Phases 16–18)**:
  - **Phase 16** (`decision_record.py`, `policy_bandit.py`, `feedback_service.py`): immutable `LearningRecord`, append-only `feedback_events` table, `build_learning_dataset()`, tenant-scoped `BoundedPolicyLearner` with propensity tracking, hard safety gate, and authenticated Flask endpoints (`/api/feedback/recommendations`, `/api/feedback/corrections`, `/api/feedback/dataset`).
  - **Phase 17** (`offline_rl.py`): `build_historical_decision_dataset()`, conservative `train_offline_policy()` (excluding unsafe actions), `evaluate_policy_offline()` (clipped IPS, SNIPS, Direct Method, ESS, safety gate), and SQLite `PolicyRegistry` (approval, promotion, rollback, audit log).
  - **Phase 18** (`adaptive_controller.py`): `AdaptivePolicyController` defaulting to **`mode="shadow"`** in `app.py` (records learning data and shadow recommendations automatically while keeping deterministic baselines live), drift monitoring (`keep | investigate | rollback`), automatic rollback, and RBAC-protected `/api/policies/<domain>/{status,promote,rollback}`.
- **Security, Auth & HITL (`hitl/`, `app.py`, `templates/index.html`, Docker & CI)**:
  - App-managed registration/login/logout with required `APP_JWT_SECRET`, SQLite `jti` revocation, shared SQLite rate limiting, separation-of-duties enforcement (`decided_by != requested_by`), `dataset_version` propagation through approval and finalization, paused-workflow idempotency, verification-before-approval ordering, and `.csv`/`.xlsx` upload UI.

---

## 2. What We Achieved

- **Unified Execution & Correct Semantics:** CLI and web share `RealEstateWorkflowGraph`; quality gate, Phase 15 EDA/features, benchmark comparison, risk semantics, honest velocity forecasting, recommendations, and 5-layer verification all run in the same pipeline.
- **Security & Governance Hardening:** Closed JWT revocation (`import json`), hardcoded `dataset_version=1`, paused-workflow idempotency, and self-approval separation-of-duties gaps; added SQLite rate limiting and RBAC-protected policy governance APIs.
- **Safe Adaptive Foundations:** Automatic learning-record capture runs in `shadow` mode so real operational data can be collected and evaluated offline (IPS/SNIPS/DM) without altering live analytical outputs.

---

## 3. What Business Purpose It Serves

- **Auditable Real Estate Analytics:** Produces deterministic, reconciled inventory, pricing, benchmark, risk, and depletion-forecast outputs across residential and commercial portfolios.
- **Honest Uncertainty Handling:** Refuses to fabricate market benchmarks, MoM changes across missing months, or depletion forecasts without dated transaction history.
- **Controlled Decision Support:** Enforces human approval bound to exact dataset versions and separation of duties while preserving immutable learning/audit trails.

---

## 4. Known Gaps & Next Steps

1. **Reset corrupted local DB:** Reset local `data/checkpoints/approvals.db` (or migrate `tests/test_flask_endpoints.py` to isolated `tmp_path` fixtures so tests never touch local runtime state).
2. **Production Hardening:** `argon2-cffi==25.1.0` is now pinned in `requirements.txt` with automatic rehashing on login (and `PBKDF2-HMAC-SHA256` at `600,000` iterations as fallback). Remaining items: pin `Dockerfile` base image digest and CI action SHAs, and add categorized `pytest` reporting in CI.
3. **Phase 13+ Data Expansion:** Wire production OCR backends into the existing optional OCR hook (`use_ocr=False` default) and validate against real-world (non-synthetic) developer datasets with domain analysts.
4. **Live LLM & Shadow Evaluation:** Set `ENABLE_LIVE_LLM=true` when deployed with a reachable Ollama host (validated behind `llm_guard.py`), and collect disjoint out-of-sample evaluation datasets before promoting any learned policy to `active`.
¬