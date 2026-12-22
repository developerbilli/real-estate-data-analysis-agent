"""False-positive management and risk validation tracking."""

from typing import Dict

VALID_RISK_DECISIONS = {
    "valid",
    "false_positive",
    "requires_investigation",
    "insufficient_evidence",
}


class RiskValidator:
    """Tracks human feedback on detected risks to measure false-positive rates."""

    def __init__(self) -> None:
        self._decisions: Dict[str, str] = {}

    def record_decision(self, risk_id: str, decision: str) -> None:
        if decision not in VALID_RISK_DECISIONS:
            raise ValueError(f"Invalid decision '{decision}'. Allowed: {sorted(VALID_RISK_DECISIONS)}")
        self._decisions[risk_id] = decision

    def false_positive_rate(self) -> float:
        if not self._decisions:
            return 0.0
        fp = sum(1 for d in self._decisions.values() if d == "false_positive")
        return round(fp / len(self._decisions), 4)

    def get_decisions(self) -> Dict[str, str]:
        return dict(self._decisions)

