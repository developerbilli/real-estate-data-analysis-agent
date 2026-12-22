"""End-to-end integration test: Ingestion -> Profiling -> Quality Gate -> Metrics -> Verification -> Insight."""

from pathlib import Path

from ingestion.loader import DatasetLoader
from insights.insight_agent import InsightAgent
from metrics.calculator import MetricCalculator
from profiling.quality_gate import DataQualityGate
from profiling.validator import RealEstateValidator
from verification.layered_verifier import LayeredVerifier

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_e2e_ingestion_to_verified_insight():
    loader = DatasetLoader()
    projects = loader.load(DATA_DIR / "projects.csv")
    units = loader.load(DATA_DIR / "units.csv")

    valid_pids = {r["project_id"] for r in projects.rows}
    u_issues = RealEstateValidator().validate_units(units.rows, valid_project_ids=valid_pids)
    orphans = [i.record_id for i in u_issues if i.rule == "orphan_unit"]

    # Quarantine orphans and proceed
    gate = DataQualityGate().evaluate(missing_columns=[], orphan_ids=orphans, quarantine_orphans=True)
    assert gate.status in ("PASS", "PASS_WITH_WARNINGS")
    assert len(gate.quarantined_ids) >= 1

    clean_units = [u for u in units.rows if u["unit_id"] not in set(gate.quarantined_ids)]
    calc = MetricCalculator()
    avg_res = calc.compute_metric("avg_price", dataset_id="ds_e2e", unit_rows=clean_units)
    assert avg_res.status == "ok" and avg_res.value is not None

    # Verify with LayeredVerifier
    v_res = LayeredVerifier().verify_all(
        unit_rows=clean_units,
        reported_metrics={"avg_price": avg_res.value},
        valid_project_ids=valid_pids,
    )
    assert v_res.passed is True

    # Generate evidence-linked insight
    insights = InsightAgent().generate_insights(
        metrics={"avg_price_per_sqft": avg_res.model_dump()},
        risks=[],
        use_llm=False,
    )
    assert len(insights) >= 1
