"""Minimal Flask web app for the Real Estate Market Intelligence Agent."""

from pathlib import Path
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from hitl.approval_manager import ApprovalManager
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "data" / "real_estate_inventory.csv"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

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

    wf_state = workflow_graph.run(
        AgentState(task_id=f"web_{abs(hash((str(dataset_path), question)))}", dataset_ids=[dataset_path.name], user_query=question),
        dataset_path=dataset_path,
    )
    vr = wf_state.verification_result or {"passed": False, "failed_layers": [], "issues": []}
    return jsonify({
        "question": wf_state.user_query,
        "plan": wf_state.completed_steps,
        "workflow_status": wf_state.execution_status,
        "insights": [i.get("summary", "") for i in wf_state.insights],
        "risks": [r.get("risk_name", "") for r in wf_state.risks],
        "recommendations": [],
        "human_review_items": [],
        "verification": {
            "passed": vr.get("passed", False),
            "checks_run": wf_state.completed_steps,
            "discrepancies": vr.get("issues", []),
        },
        "is_simulated": dataset_path == DEFAULT_DATASET,
        "dataset_name": dataset_path.name,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)

