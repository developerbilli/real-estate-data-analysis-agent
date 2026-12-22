"""CLI entrypoint using the canonical RealEstateWorkflowGraph pipeline."""

import argparse
import hashlib
from pathlib import Path

from hitl.approval_manager import ApprovalManager
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "data" / "units.csv"

DEMO_QUESTIONS = [
    "How many residential and commercial projects are currently available?",
    "Which areas have the highest property prices?",
    "Compare residential and commercial properties.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Estate Market Intelligence Agent")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to CSV dataset")
    parser.add_argument("--question", type=str, help="Single business question to answer")
    args = parser.parse_args()

    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(BASE_DIR / "data" / "checkpoints"),
        approval_manager=ApprovalManager(storage_path=BASE_DIR / "data" / "checkpoints" / "approvals.json"),
    )
    questions = [args.question] if args.question else DEMO_QUESTIONS
    for q in questions:
        tid = f"cli_{hashlib.sha256(q.encode('utf-8')).hexdigest()[:12]}"
        state = graph.run(AgentState(task_id=tid, dataset_ids=[args.dataset.name], user_query=q), dataset_path=args.dataset)
        print(f"QUESTION: {q} | STATUS: {state.execution_status} | STEPS: {state.completed_steps}")


if __name__ == "__main__":
    main()
