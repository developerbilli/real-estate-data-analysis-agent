"""Backend-enforced approval policies."""

from typing import Set

APPROVAL_REQUIRED_ACTIONS: Set[str] = {
    "ambiguous_property_classification",
    "material_data_cleaning",
    "metric_definition_change",
    "benchmark_selection",
    "consequential_risk_interpretation",
    "final_report_publication",
    "external_action",
}


class UnauthorizedActionError(PermissionError):
    """Raised when an action requiring human approval is attempted without backend authorization."""


def requires_approval(action: str) -> bool:
    return action in APPROVAL_REQUIRED_ACTIONS

