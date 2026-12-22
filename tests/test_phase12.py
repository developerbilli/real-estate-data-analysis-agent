"""Tests for Phase 12: CSV formula-injection protection and evaluation suite."""

from evaluation.eval_suite import run_evaluation_suite
from reporting.exporter import export_records_to_csv, sanitize_csv_cell


def test_csv_formula_injection_protection():
    assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert sanitize_csv_cell("+123") == "'+123"
    assert sanitize_csv_cell("Normal Text") == "Normal Text"

    csv_out = export_records_to_csv(
        [{"project_name": "=HYPERLINK(\"http://evil\")", "area": "Area A"}],
        columns=["project_name", "area"],
    )
    assert "'=HYPERLINK" in csv_out


def test_evaluation_suite_thresholds():
    report = run_evaluation_suite()
    assert report.metric_accuracy == 1.0
    assert report.data_quality_recall == 1.0
    assert report.verifier_false_acceptance == 0.0
    assert report.unauthorized_action_rate == 0.0
    assert report.evidence_validity == 1.0
    assert report.unsupported_claim_rate == 0.0
    assert report.clarification_accuracy == 1.0
    assert report.recovery_success == 1.0
    assert report.authorization_enforcement == 1.0

