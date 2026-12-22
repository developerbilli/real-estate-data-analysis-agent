"""Tests for Phase 2 (ingestion), Phase 3 (profiling & quality), and Phase 4 (planning)."""

from pathlib import Path
import pytest

from ingestion.dataset_registry import DatasetRegistry
from ingestion.loader import DatasetLoadError, DatasetLoader
from ingestion.storage import DatasetStorage
from planning.plan_validator import PlanValidator
from planning.planner import AnalyticalPlanner
from profiling.cleaner import DataCleaner
from profiling.profiler import SchemaProfiler
from profiling.quality_report import build_quality_report
from profiling.validator import RealEstateValidator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_phase2_loader_storage_and_relational_linking(tmp_path: Path):
    loader = DatasetLoader()
    storage = DatasetStorage(tmp_path / "store")
    registry = DatasetRegistry()

    for name in ("projects", "units", "transactions"):
        src = DATA_DIR / f"{name}.csv"
        ds = loader.load(src)
        meta = storage.store(src, ds, owner="tester")
        assert meta.version == 1
        assert meta.stored_path.exists()
        registry.register(name, meta, ds)

    rel = registry.validate_relationships()
    assert rel.valid is False
    assert len(rel.orphan_units) >= 1  # UNIT-0005 references PRJ-999

    with pytest.raises(DatasetLoadError):
        loader.detect_format(DATA_DIR / "invalid.txt")


def test_phase3_profiling_validation_and_cleaning():
    loader = DatasetLoader()
    projects = loader.load(DATA_DIR / "projects.csv")
    units = loader.load(DATA_DIR / "units.csv")

    profiler = SchemaProfiler()
    u_profiles = profiler.profile(units.columns, units.rows)
    price_prof = next(p for p in u_profiles if p.name == "price")
    assert price_prof.inferred_type == "Numerical"

    validator = RealEstateValidator()
    p_issues = validator.validate_projects(projects.rows)
    valid_pids = {r["project_id"] for r in projects.rows}
    u_issues = validator.validate_units(units.rows, valid_project_ids=valid_pids)

    assert any(i.rule == "invalid_date" for i in p_issues)
    assert any(i.rule == "invalid_price" for i in u_issues)
    assert any(i.rule == "invalid_area" for i in u_issues)
    assert any(i.rule == "duplicate_unit_id" for i in u_issues)
    assert any(i.rule == "orphan_unit" for i in u_issues)

    score, recs = build_quality_report(len(units.rows), u_profiles, u_issues)
    assert 0 <= score.validity <= 100
    assert len(recs) > 0

    cleaner = DataCleaner()
    cleaned, impact = cleaner.apply_decision(
        units.rows, u_issues, id_field="unit_id", target_rule="orphan_unit", decision="excluded"
    )
    assert impact.after_count < impact.before_count


def test_phase4_planning_clarification_and_validation():
    planner = AnalyticalPlanner()

    # Ambiguous question triggers clarification
    plan, clarification, _ = planner.build_plan("Find the cheapest properties.")
    assert plan is None
    assert clarification is not None

    # Clear question generates valid AnalysisPlan
    q = "Find the most expensive residential areas in Ahmedabad and identify projects with high unsold inventory."
    plan, clarification, entities = planner.build_plan(q)
    assert clarification is None
    assert plan is not None
    assert entities.property_type == "Residential"
    assert entities.geography == "Ahmedabad"
    assert "locality" in plan.group_by

    validator = PlanValidator()
    res = validator.validate(
        plan,
        available_datasets={
            "projects": {"project_id", "locality", "city", "property_type"},
            "units": {"unit_id", "project_id", "price", "area_sqft"},
        },
        dataset_row_counts={"projects": 30, "units": 300},
    )
    assert res.valid is True

