"""Tests for Data-Quality Gates."""

from profiling.quality_gate import DataQualityGate


def test_quality_gate_blocks_schema_and_fk_failures():
    gate = DataQualityGate()

    res_schema = gate.evaluate(missing_columns=["price"], orphan_ids=[])
    assert res_schema.status == "BLOCKED"

    res_fk = gate.evaluate(missing_columns=[], orphan_ids=["UNIT-0005"], quarantine_orphans=False)
    assert res_fk.status == "BLOCKED"

    res_quarantine = gate.evaluate(
        missing_columns=[],
        orphan_ids=["UNIT-0005"],
        missing_value_pct=2.5,
        quarantine_orphans=True,
    )
    assert res_quarantine.status == "PASS_WITH_WARNINGS"
    assert res_quarantine.quarantined_ids == ["UNIT-0005"]


def test_quality_gate_flags_outliers_and_uncertain_normalization():
    gate = DataQualityGate()
    res = gate.evaluate(missing_columns=[], orphan_ids=[], outlier_count=2, uncertain_normalizations=1)
    assert res.status == "NEEDS_HUMAN_REVIEW"
    assert len(res.review_reasons) == 2

