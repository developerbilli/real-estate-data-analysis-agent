"""Conditional routing for the multi-agent workflow."""

from .state import AgentState


def route_after_verification(state: AgentState, max_retries: int = 2) -> str:
    vr = state.verification_result or {}
    if vr.get("passed", False):
        if state.approval_status == "pending":
            return "human_approval"
        return "report_generation"
    if state.iteration_count >= max_retries:
        return "blocked"
    return "correction"


def route_after_approval(state: AgentState) -> str:
    if state.approval_status == "approved":
        return "report_generation"
    if state.approval_status == "rejected":
        return "blocked"
    return "human_approval"

