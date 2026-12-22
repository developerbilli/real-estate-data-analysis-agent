"""CLI entrypoint for the Real Estate Market Intelligence & Inventory Analysis Agent."""

import argparse
from pathlib import Path

from agents.orchestrator import RealEstateOrchestrator

DEFAULT_DATASET = Path(__file__).parent / "data" / "real_estate_inventory.csv"

DEMO_QUESTIONS = [
    "How many residential and commercial projects are currently available?",
    "Which areas have the highest property prices?",
    "Compare residential and commercial properties.",
    "Show me properties available under ₹50 lakh.",
    "Which area should we focus on if we want to launch a new residential project?",
]


def print_report(report) -> None:
    print("=" * 72)
    print(f"QUESTION: {report.question}")
    print(f"PLAN: {' -> '.join(report.plan)}")
    print("-" * 72)
    print("INSIGHTS:")
    for item in report.insights:
        print(f"  - {item}")
    if report.risks:
        print("\nRISKS:")
        for r in report.risks:
            print(f"  ! {r}")
    if report.recommendations:
        print("\nRECOMMENDATIONS:")
        for rec in report.recommendations:
            print(f"  * {rec}")
    if report.human_review_items:
        print(f"\nHUMAN REVIEW REQUIRED ({len(report.human_review_items)} items):")
        for h in report.human_review_items:
            print(f"  [?] {h.anomaly_type}: {h.description} -> {h.suggested_action}")
    print(
        f"\nVERIFICATION: {'PASSED' if report.verification.passed else 'FAILED'} "
        f"(checks: {', '.join(report.verification.checks_run)})"
    )
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Estate Market Intelligence Agent")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to CSV dataset")
    parser.add_argument("--question", type=str, help="Single business question to answer")
    args = parser.parse_args()

    orchestrator = RealEstateOrchestrator()
    questions = [args.question] if args.question else DEMO_QUESTIONS
    for q in questions:
        report = orchestrator.answer_question(args.dataset, q)
        print_report(report)


if __name__ == "__main__":
    main()

