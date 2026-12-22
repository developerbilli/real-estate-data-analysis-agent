"""Stage 5 & 6: Residential vs. Commercial segmentation, forecasting in canonical workflow, and tenant isolation."""

from pathlib import Path
from metrics.calculator import MetricCalculator
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState
from hitl.approval_manager import ApprovalManager


def test_stage5_residential_vs_commercial_segmentation():
    units = [
        {"unit_id": "U1", "project_id": "P1", "property_type": "Residential", "availability_status": "Available", "price": 4_000_000, "area_sqft": 1000},
        {"unit_id": "U2", "project_id": "P1", "property_type": "Residential", "availability_status": "Sold", "price": 6_000_000, "area_sqft": 1200},
        {"unit_id": "U3", "project_id": "P2", "property_type": "Commercial", "availability_status": "Available", "price": 12_000_000, "area_sqft": 2000},
    ]
    calc = MetricCalculator()
    res_avg = calc.compute_metric("avg_price", dataset_id="ds_s5", unit_rows=units, filters_applied={"property_type": "Residential"})
    com_avg = calc.compute_metric("avg_price", dataset_id="ds_s5", unit_rows=units, filters_applied={"property_type": "Commercial"})
    assert res_avg.value == 5_000_000.0
    assert com_avg.value == 12_000_000.0


def test_stage6_forecasting_integrated_in_canonical_workflow(tmp_path: Path):
    csv_file = tmp_path / "units_s6.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,transaction_date\n"
        "U1,P1,Available,5000000,1000,\n"
        "U2,P1,Available,5500000,1100,\n"
        "U3,P1,Sold,6000000,1200,2026-11-15\n",
        encoding="utf-8",
    )
    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app.db"),
    )
    state = graph.run(
        AgentState(task_id="task_s6_fc", dataset_ids=["ds_s6"], user_query="Forecast depletion"),
        dataset_path=csv_file,
    )
    assert state.forecast_summary is not None
    assert state.forecast_summary["status"] == "ok"
    assert state.forecast_summary["months_to_deplete"] > 0
    assert state.forecast_summary["velocity_source"] == "observed_transactions_1m"
