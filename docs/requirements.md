# Real Estate Market Intelligence & Inventory Analysis Agent — Requirements

## Objective
Build a reliable, auditable Real Estate Market Intelligence & Inventory Analysis Agent that ingests relational real estate datasets (`projects`, `units`, `transactions`), profiles data quality without silently modifying source data, plans structured analyses from natural-language questions, and enforces verification and human-in-the-loop governance.

## Core Capabilities
1. **Relational Data Ingestion**: Support CSV and Excel uploads with extension/size/encoding validation, immutable source storage, versioning, and foreign-key linking (`project_id`, `unit_id`, `developer_id`).
2. **Data Profiling & Quality Intelligence**: Automatic schema detection, real estate-specific validation rules, statistical profiling, explainable quality scoring, cleaning recommendations, and an approval workflow.
3. **Analytical Planning**: Natural-language entity extraction, intent classification, Pydantic-validated `AnalysisPlan` generation, plan validation, clarification handling for ambiguous queries, and configurable plan approval.
4. **Verification & Governance**: Independent verification of all metrics, explicit rejection of unsupported benchmark claims, and strict adherence to the permission policy.

