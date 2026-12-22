"""Minimal Flask web app for the Real Estate Market Intelligence Agent."""

from pathlib import Path
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from agents.orchestrator import RealEstateOrchestrator
from hitl.approval_manager import ApprovalManager
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "data" / "real_estate_inventory.csv"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

orchestrator = RealEstateOrchestrator()
workflow_graph = RealEstateWorkflowGraph(
    checkpointer=DurableCheckpointer(BASE_DIR / "data" / "checkpoints"),
    approval_manager=ApprovalManager(),
)


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/ready")
def ready():
    if not DEFAULT_DATASET.exists():
        return jsonify({"status": "not_ready", "reason": "default dataset missing"}), 503
    return jsonify({"status": "ready"}), 200


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_dataset():
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400
    f = request.files["file"]
    if not f.filename or not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a valid .csv file."}), 400

    filename = secure_filename(f.filename)
    dest = UPLOAD_DIR / filename
    f.save(dest)
    return jsonify({"dataset_path": str(dest), "filename": filename})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    dataset_path = Path(payload.get("dataset_path") or DEFAULT_DATASET)
    if not dataset_path.exists():
        return jsonify({"error": "Dataset file not found."}), 404

    report = orchestrator.answer_question(dataset_path, question)
    wf_state = workflow_graph.run(
        AgentState(task_id=f"web_{abs(hash(question))}", dataset_ids=[dataset_path.name], user_query=question),
        dataset_path=dataset_path,
    )
    return jsonify({
        "question": report.question,
        "plan": report.plan,
        "workflow_status": wf_state.execution_status,
        "insights": report.insights,
        "risks": report.risks,
        "recommendations": report.recommendations,
        "human_review_items": [
            {
                "anomaly_type": h.anomaly_type,
                "description": h.description,
                "suggested_action": h.suggested_action,
            }
            for h in report.human_review_items
        ],
        "verification": {
            "passed": report.verification.passed,
            "checks_run": report.verification.checks_run,
            "discrepancies": report.verification.discrepancies,
        },
        "is_simulated": dataset_path == DEFAULT_DATASET,
        "dataset_name": dataset_path.name,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)

