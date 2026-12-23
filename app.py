"""Minimal Flask web app with server-side dataset_id resolution and ownership checks."""

import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Dict, Any
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from data_prep.cleaning_pipeline import apply_approved_fixes, run_cleaning_pipeline
from data_prep.unstructured_extractor import extract_project_from_file, write_structured_project_csv
from ingestion.loader import DatasetLoader
from reporting.exporter import sanitize_csv_cell
from hitl.approval_manager import ApprovalManager
from hitl.approval_policy import UnauthorizedActionError
from hitl.auth import (
    create_jwt_token,
    get_jwt_secret,
    hash_password,
    verify_jwt_token,
    verify_password_and_rehash,
)
from learning.adaptive_controller import AdaptivePolicyController
from learning.feedback_service import FeedbackLearningService
from learning.offline_rl import PolicyRegistry
from hitl.security import authorize_action, safe_upload_path, validate_archive_resource_limits
from ingestion.storage import DatasetStorage
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.scalability import ConcurrencyLimitError, UserConcurrencyLimiter
from orchestration.state import AgentState

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB request-size limit
get_jwt_secret()  # Fail startup if APP_JWT_SECRET is missing or too short

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "data" / "real_estate_inventory.csv"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DATASET_DB_PATH = BASE_DIR / "data" / "checkpoints" / "datasets.db"
DATASET_DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _init_dataset_db() -> None:
    with sqlite3.connect(DATASET_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                path TEXT NOT NULL,
                filename TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                checksum TEXT NOT NULL DEFAULT ''
            )
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(datasets)").fetchall()}
        if "version" not in cols:
            conn.execute("ALTER TABLE datasets ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
        if "checksum" not in cols:
            conn.execute("ALTER TABLE datasets ADD COLUMN checksum TEXT NOT NULL DEFAULT ''")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cleaning_fix_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id TEXT NOT NULL,
                source_version INTEGER NOT NULL,
                new_dataset_id TEXT,
                new_version INTEGER,
                fix_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                requested_by TEXT NOT NULL,
                decided_by TEXT NOT NULL,
                approver_role TEXT NOT NULL,
                checksum TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO datasets (dataset_id, owner, path, filename) VALUES (?, ?, ?, ?)",
            ("ds_default", "public", str(DEFAULT_DATASET), DEFAULT_DATASET.name),
        )


_init_dataset_db()

feedback_service = FeedbackLearningService(
    records_db_path=BASE_DIR / "data" / "learning_records.db",
    policy_db_path=BASE_DIR / "data" / "learning_policy.db",
)
policy_registry = PolicyRegistry(db_path=BASE_DIR / "data" / "policy_registry.db")
adaptive_controller = AdaptivePolicyController(
    feedback_service=feedback_service,
    policy_registry=policy_registry,
    mode="shadow",
)
workflow_graph = RealEstateWorkflowGraph(
    checkpointer=DurableCheckpointer(BASE_DIR / "data" / "checkpoints"),
    approval_manager=ApprovalManager(storage_path=BASE_DIR / "data" / "checkpoints" / "approvals.json"),
    feedback_service=feedback_service,
    adaptive_controller=adaptive_controller,
)
concurrency_limiter = UserConcurrencyLimiter(max_concurrent_per_user=4)
MAX_REQUESTS_PER_MINUTE = 30


def _ensure_security_tables() -> None:
    with sqlite3.connect(DATASET_DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS rate_limits (key TEXT NOT NULL, ts REAL NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS revoked_tokens (jti TEXT PRIMARY KEY, revoked_at REAL NOT NULL)")
        conn.commit()


_ensure_security_tables()


def _check_rate_limit(user_id: str) -> None:
    now = time.time()
    cutoff = now - 60.0
    with sqlite3.connect(DATASET_DB_PATH) as conn:
        conn.execute("DELETE FROM rate_limits WHERE key = ? AND ts < ?", (user_id, cutoff))
        count = conn.execute("SELECT COUNT(*) FROM rate_limits WHERE key = ?", (user_id,)).fetchone()[0]
        if count >= MAX_REQUESTS_PER_MINUTE:
            conn.commit()
            raise RuntimeError("Rate limit exceeded. Try again later.")
        conn.execute("INSERT INTO rate_limits (key, ts) VALUES (?, ?)", (user_id, now))
        conn.commit()


def _extract_jti(token: str) -> str:
    import base64
    parts = token.split(".")
    if len(parts) != 3:
        return ""
    padded = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        return str(payload.get("jti", ""))
    except Exception:
        return ""


def _require_authenticated_user():
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise PermissionError("Missing or invalid Authorization Bearer token.")
    token = auth_header[len("Bearer "):].strip()
    try:
        user_id, _token_role = verify_jwt_token(token)
        jti = _extract_jti(token)
        with sqlite3.connect(DATASET_DB_PATH) as conn:
            if jti:
                rev = conn.execute("SELECT 1 FROM revoked_tokens WHERE jti = ?", (jti,)).fetchone()
                if rev:
                    raise PermissionError("Token has been revoked.")
            row = conn.execute("SELECT role FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if not row:
            raise PermissionError("User account does not exist.")
        return user_id, row[0]
    except ValueError as exc:
        raise PermissionError(str(exc)) from exc


def _get_owned_dataset(dataset_id: str, user_id: str):
    with sqlite3.connect(DATASET_DB_PATH) as conn:
        row = conn.execute(
            "SELECT owner, path, version FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
    if not row:
        raise KeyError(f"Dataset '{dataset_id}' not found.")
    owner, path_str, version = row
    if owner != "public" and owner != user_id:
        raise PermissionError(f"User '{user_id}' is not authorized to access dataset '{dataset_id}'.")
    resolved = Path(path_str).resolve()
    allowed_roots = (DEFAULT_DATASET.resolve(), UPLOAD_DIR.resolve())
    if resolved != allowed_roots[0] and allowed_roots[1] not in resolved.parents:
        raise PermissionError(f"Dataset '{dataset_id}' path is outside allowed storage.")
    return resolved, owner, int(version)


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


@app.route("/api/auth/register", methods=["POST"])
def register_user():
    payload = request.get_json(silent=True) or {}
    user_id = str(payload.get("user_id") or "").strip()
    password = str(payload.get("password") or "")
    if not user_id:
        return jsonify({"error": "user_id is required."}), 400
    try:
        _check_rate_limit(f"reg:{user_id}")
        pw_hash = hash_password(password)
        with sqlite3.connect(DATASET_DB_PATH) as conn:
            conn.execute(
                "INSERT INTO users (user_id, password_hash, role) VALUES (?, ?, ?)",
                (user_id, pw_hash, "analyst"),
            )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except sqlite3.IntegrityError:
        return jsonify({"error": "User already exists."}), 409
    return jsonify({"user_id": user_id, "role": "analyst"}), 201


@app.route("/api/auth/login", methods=["POST"])
def login_user():
    payload = request.get_json(silent=True) or {}
    user_id = str(payload.get("user_id") or "").strip()
    password = str(payload.get("password") or "")
    try:
        _check_rate_limit(f"login:{user_id}")
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 429
    with sqlite3.connect(DATASET_DB_PATH) as conn:
        row = conn.execute("SELECT password_hash, role FROM users WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        return jsonify({"error": "Invalid credentials."}), 401
    is_valid, upgraded_hash = verify_password_and_rehash(password, row[0])
    if not is_valid:
        return jsonify({"error": "Invalid credentials."}), 401
    if upgraded_hash is not None:
        with sqlite3.connect(DATASET_DB_PATH) as conn:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE user_id = ? AND password_hash = ?",
                (upgraded_hash, user_id, row[0]),
            )
            conn.commit()
    token = create_jwt_token(user_id=user_id, role=row[1])
    return jsonify({"access_token": token, "token_type": "Bearer"}), 200


@app.route("/api/auth/logout", methods=["POST"])
def logout_user():
    try:
        _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    token = request.headers.get("Authorization", "")[len("Bearer "):].strip()
    jti = _extract_jti(token)
    if jti:
        with sqlite3.connect(DATASET_DB_PATH) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO revoked_tokens (jti, revoked_at) VALUES (?, ?)",
                (jti, time.time()),
            )
            conn.commit()
    return jsonify({"status": "logged_out"})


@app.route("/api/upload", methods=["POST"])
def upload_dataset():
    try:
        user_id, role = _require_authenticated_user()
        authorize_action(role=role, action="upload_dataset", dataset_owner=user_id, actor=user_id)
        _check_rate_limit(user_id)
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    except UnauthorizedActionError as exc:
        return jsonify({"error": str(exc)}), 403
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 429

    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Please upload a valid .csv, .xlsx, .txt, .json, .pdf, or .docx file."}), 400
    lower_name = f.filename.lower()
    is_structured = lower_name.endswith((".csv", ".xlsx"))
    is_unstructured = lower_name.endswith((".txt", ".json", ".pdf", ".docx"))
    if not is_structured and not is_unstructured:
        return jsonify({"error": "Please upload a valid .csv, .xlsx, .txt, .json, .pdf, or .docx file."}), 400

    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    clean_name = secure_filename(f.filename)
    dest = safe_upload_path(UPLOAD_DIR, f"{dataset_id}_{clean_name}")
    f.save(dest)
    if lower_name.endswith((".xlsx", ".docx")):
        try:
            validate_archive_resource_limits(dest)
        except ValueError as exc:
            dest.unlink(missing_ok=True)
            return jsonify({"error": f"Upload rejected by resource limit check: {exc}"}), 400
    checksum = DatasetStorage.compute_checksum(dest)
    if is_unstructured:
        use_ocr = str(request.form.get("use_ocr", "false")).lower() == "true"
        structured_name = f"{clean_name}.structured.csv"
        structured_dest = safe_upload_path(UPLOAD_DIR, f"{dataset_id}_{structured_name}")
        try:
            extracted = extract_project_from_file(dest, use_ocr=use_ocr)
            materialized = write_structured_project_csv(
                extracted,
                structured_dest,
                project_id=f"PRJ-{dataset_id[3:].upper()}",
            )
            structured_checksum = DatasetStorage.compute_checksum(structured_dest)
            with sqlite3.connect(DATASET_DB_PATH) as conn:
                prev_ver = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM datasets WHERE owner = ? AND filename = ?",
                    (user_id, structured_name),
                ).fetchone()[0]
                version = int(prev_ver) + 1
                conn.execute(
                    "INSERT INTO datasets (dataset_id, owner, path, filename, version, checksum) VALUES (?, ?, ?, ?, ?, ?)",
                    (dataset_id, user_id, str(structured_dest), structured_name, version, structured_checksum),
                )
        except Exception as exc:
            dest.unlink(missing_ok=True)
            structured_dest.unlink(missing_ok=True)
            return jsonify({"error": f"Document extraction failed: {exc}"}), 400
        return jsonify({
            "dataset_id": dataset_id,
            "document_id": dataset_id,
            "filename": clean_name,
            "structured_filename": structured_name,
            "version": version,
            "checksum": structured_checksum,
            "source_checksum": checksum,
            "kind": "unstructured_document",
            "needs_human_review": materialized["needs_human_review"],
            "review_fields": materialized["review_fields"],
            "extracted_record": extracted.model_dump(),
        })
    try:
        with sqlite3.connect(DATASET_DB_PATH) as conn:
            prev_ver = conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM datasets WHERE owner = ? AND filename = ?",
                (user_id, clean_name),
            ).fetchone()[0]
            version = int(prev_ver) + 1
            conn.execute(
                "INSERT INTO datasets (dataset_id, owner, path, filename, version, checksum) VALUES (?, ?, ?, ?, ?, ?)",
                (dataset_id, user_id, str(dest), clean_name, version, checksum),
            )
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return jsonify({"dataset_id": dataset_id, "filename": clean_name, "version": version, "checksum": checksum})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401

    payload = request.get_json(silent=True) or {}
    if "dataset_path" in payload:
        return jsonify({"error": "Arbitrary dataset_path is not permitted; use dataset_id."}), 400

    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    dataset_id = payload.get("dataset_id") or "ds_default"
    try:
        dataset_path, owner, dataset_version = _get_owned_dataset(dataset_id, user_id)
        authorize_action(role=role, action="run_analysis", dataset_owner=user_id if owner == "public" else owner, actor=user_id)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except (PermissionError, UnauthorizedActionError) as exc:
        return jsonify({"error": str(exc)}), 403

    try:
        _check_rate_limit(user_id)
        concurrency_limiter.acquire(user_id)
    except (RuntimeError, ConcurrencyLimitError) as exc:
        return jsonify({"error": str(exc)}), 429

    req_key = (
        request.headers.get("Idempotency-Key")
        or payload.get("idempotency_key")
        or uuid.uuid4().hex[:16]
    )
    task_hash = hashlib.sha256(
        f"{user_id}:{dataset_id}:v{dataset_version}:{req_key}:{question}".encode("utf-8")
    ).hexdigest()[:16]
    try:
        wf_state = workflow_graph.run(
            AgentState(task_id=f"web_{task_hash}", dataset_ids=[dataset_id], user_query=question),
            dataset_path=dataset_path,
            require_final_approval=True,
            requested_by=user_id,
            dataset_version=dataset_version,
        )
    finally:
        concurrency_limiter.release(user_id)
    vr = wf_state.verification_result or {"passed": False, "failed_layers": [], "issues": []}
    return jsonify({
        "question": wf_state.user_query,
        "plan": wf_state.completed_steps,
        "workflow_status": wf_state.execution_status,
        "pending_approval_id": wf_state.pending_approval_id,
        "insights": [i.get("summary", "") for i in wf_state.insights],
        "risks": [r.get("risk_name", "") for r in wf_state.risks],
        "recommendations": wf_state.recommendations,
        "human_review_items": [],
        "verification": {
            "passed": vr.get("passed", False),
            "checks_run": wf_state.completed_steps,
            "discrepancies": vr.get("issues", []),
        },
        "is_simulated": dataset_id == "ds_default",
        "dataset_id": dataset_id,
    })


@app.route("/api/approvals/<approval_id>", methods=["GET"])
def get_approval(approval_id: str):
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    req = workflow_graph.approval_manager.get_request(approval_id)
    if not req:
        return jsonify({"error": "Approval request not found."}), 404
    if role not in ("admin", "approver") and req.requested_by != user_id:
        return jsonify({"error": "Forbidden: cannot access another user's approval."}), 403
    return jsonify(req.model_dump()), 200


@app.route("/api/approvals/<approval_id>/decide", methods=["POST"])
def decide_approval(approval_id: str):
    try:
        user_id, current_role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401

    payload = request.get_json(silent=True) or {}
    decision = str(payload.get("decision") or "").strip()
    try:
        req = workflow_graph.approval_manager._decide_internal(
            approval_id=approval_id,
            decision=decision,
            decided_by=user_id,
            approver_role=current_role,
        )
        resumed_state = None
        if decision == "approved" and req.request_id:
            resumed_state = workflow_graph.resume(req.request_id)
    except UnauthorizedActionError as exc:
        return jsonify({"error": str(exc)}), 403
    except (KeyError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    resp = req.model_dump()
    if resumed_state is not None:
        resp["workflow_status"] = resumed_state.execution_status
        resp["final_report"] = resumed_state.final_report
    return jsonify(resp), 200


@app.route("/api/feedback/recommendations", methods=["POST"])
def submit_recommendation_feedback():
    try:
        user_id, _role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    payload = request.get_json(silent=True) or {}
    decision_id = str(payload.get("decision_id") or "").strip()
    accepted = payload.get("accepted")
    if not decision_id or not isinstance(accepted, bool):
        return jsonify({"error": "decision_id (str) and accepted (bool) are required."}), 400
    try:
        ev = feedback_service.record_recommendation_feedback(
            decision_id=decision_id,
            accepted=accepted,
            submitted_by=user_id,
            tenant_id=user_id,
            recommendation_id=payload.get("recommendation_id"),
            notes=str(payload.get("notes") or "")[:500],
        )
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    return jsonify(ev.model_dump()), 201


@app.route("/api/feedback/corrections", methods=["POST"])
def submit_analyst_correction():
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    payload = request.get_json(silent=True) or {}
    decision_id = str(payload.get("decision_id") or "").strip()
    field_name = str(payload.get("field_name") or "").strip()
    if not decision_id or not field_name:
        return jsonify({"error": "decision_id and field_name are required."}), 400
    # Only admin/approver roles can mark a correction as verified ground truth
    verified = bool(payload.get("verified", False)) and role in ("admin", "approver")
    try:
        ev = feedback_service.record_analyst_correction(
            decision_id=decision_id,
            field_name=field_name,
            original_value=payload.get("original_value"),
            corrected_value=payload.get("corrected_value"),
            reason=str(payload.get("reason") or "")[:500],
            submitted_by=user_id,
            tenant_id=user_id,
            verified=verified,
        )
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    return jsonify(ev.model_dump()), 201


@app.route("/api/feedback/dataset", methods=["GET"])
def get_learning_dataset():
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    domain = request.args.get("domain") or None
    only_with_feedback = request.args.get("only_with_feedback", "false").lower() == "true"
    tenant_scope = None if role == "admin" else user_id
    dataset = feedback_service.export_learning_dataset(
        domain=domain,
        tenant_id=tenant_scope,
        only_with_feedback=only_with_feedback,
    )
    return jsonify({
        "summary": feedback_service.summary(tenant_id=tenant_scope),
        "dataset": dataset,
    }), 200


@app.route("/api/policies/<domain>/status", methods=["GET"])
def get_policy_status(domain: str):
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    if role not in ("admin", "approver"):
        return jsonify({"error": "Forbidden: admin or approver role required."}), 403
    requested_tenant = (request.args.get("tenant_id") or "").strip() or None
    if role != "admin":
        if requested_tenant and requested_tenant != user_id:
            return jsonify({"error": "Forbidden: cannot inspect another tenant's or global policy."}), 403
        effective_tenant = user_id
    else:
        effective_tenant = requested_tenant or "__global__"
    active = policy_registry.get_active_policy(domain, tenant_id=effective_tenant)
    drift = adaptive_controller.monitor_policy_drift(domain=domain, tenant_id=effective_tenant)
    return jsonify({
        "domain": domain,
        "tenant_id": effective_tenant,
        "policy_scope": "global" if effective_tenant == "__global__" else "tenant",
        "active_policy": active.model_dump() if active else None,
        "drift_report": drift.model_dump(),
    }), 200


@app.route("/api/policies/<domain>/promote", methods=["POST"])
def promote_policy(domain: str):
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    if role not in ("admin", "approver"):
        return jsonify({"error": "Forbidden: admin or approver role required."}), 403
    payload = request.get_json(silent=True) or {}
    version = str(payload.get("version") or "").strip()
    if not version:
        return jsonify({"error": "version is required."}), 400
    target_tenant = str(payload.get("tenant_id") or "").strip() or (user_id if role != "admin" else "__global__")
    try:
        policy_registry.approve_policy(
            domain=domain, version=version, approved_by=user_id, approver_role=role,
            tenant_id=target_tenant, actor_tenant_id=user_id,
        )
        active = policy_registry.activate_policy(
            domain=domain, version=version, actor=user_id,
            tenant_id=target_tenant, approver_role=role, actor_tenant_id=user_id,
        )
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({
        "status": "active",
        "tenant_id": target_tenant,
        "policy_scope": "global" if target_tenant == "__global__" else "tenant",
        "policy": active.model_dump(),
    }), 200


@app.route("/api/policies/<domain>/rollback", methods=["POST"])
def rollback_policy(domain: str):
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    if role not in ("admin", "approver"):
        return jsonify({"error": "Forbidden: admin or approver role required."}), 403
    payload = request.get_json(silent=True) or {}
    target_version = str(payload.get("target_version") or "").strip()
    reason = str(payload.get("reason") or "")[:300]
    if not target_version:
        return jsonify({"error": "target_version is required."}), 400
    target_tenant = str(payload.get("tenant_id") or "").strip() or (user_id if role != "admin" else "__global__")
    try:
        restored = policy_registry.rollback_policy(
            domain=domain, target_version=target_version, actor=user_id, reason=reason,
            tenant_id=target_tenant, approver_role=role, actor_tenant_id=user_id,
        )
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({
        "status": "rolled_back_to",
        "tenant_id": target_tenant,
        "policy_scope": "global" if target_tenant == "__global__" else "tenant",
        "policy": restored.model_dump(),
    }), 200


@app.route("/api/policies/<domain>/check-drift", methods=["POST"])
def check_policy_drift_and_recover(domain: str):
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    if role not in ("admin", "approver"):
        return jsonify({"error": "Forbidden: admin or approver role required."}), 403
    payload = request.get_json(silent=True) or {}
    fallback_version = str(payload.get("fallback_version") or "").strip() or None
    min_window_samples = int(payload.get("min_window_samples", 5))
    target_tenant = str(payload.get("tenant_id") or "").strip() or (user_id if role != "admin" else "__global__")
    try:
        result = adaptive_controller.promote_or_rollback_on_drift(
            domain=domain,
            fallback_version=fallback_version,
            actor=user_id,
            min_window_samples=max(1, min_window_samples),
            tenant_id=target_tenant,
            approver_role=role,
            actor_tenant_id=user_id,
        )
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 403
    except (KeyError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result), 200


@app.route("/api/datasets/<dataset_id>/cleaning-fixes", methods=["GET"])
def list_dataset_cleaning_fixes(dataset_id: str):
    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    with sqlite3.connect(DATASET_DB_PATH) as conn:
        row = conn.execute(
            "SELECT owner, path, filename, version, checksum FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        audit_rows = conn.execute(
            """
            SELECT dataset_id, source_version, new_dataset_id, new_version, fix_id, decision,
                   requested_by, decided_by, approver_role, checksum, timestamp
            FROM cleaning_fix_audit
            WHERE dataset_id = ? OR new_dataset_id = ?
            ORDER BY id ASC
            """,
            (dataset_id, dataset_id),
        ).fetchall()
    if not row:
        return jsonify({"error": f"Dataset '{dataset_id}' not found."}), 404
    owner, path_str, filename, version, checksum = row
    if owner != "public" and owner != user_id and role not in ("admin", "approver"):
        return jsonify({"error": "Forbidden: cannot inspect another user's dataset fixes."}), 403
    ds = DatasetLoader().load(Path(path_str))
    res = run_cleaning_pipeline(ds.rows)
    return jsonify({
        "dataset_id": dataset_id,
        "filename": filename,
        "version": version,
        "checksum": checksum,
        "cleaning_checksum": res.dataset_checksum,
        "quality_summary": res.quality_summary,
        "suggested_fixes": res.suggested_fixes,
        "quarantined_count": len(res.quarantined_rows),
        "audit_history": [
            {
                "dataset_id": a[0], "source_version": a[1], "new_dataset_id": a[2],
                "new_version": a[3], "fix_id": a[4], "decision": a[5],
                "requested_by": a[6], "decided_by": a[7], "approver_role": a[8],
                "checksum": a[9], "timestamp": a[10],
            }
            for a in audit_rows
        ],
    }), 200


@app.route("/api/datasets/<dataset_id>/cleaning-fixes/apply", methods=["POST"])
def apply_dataset_cleaning_fixes(dataset_id: str):
    import csv
    from datetime import datetime, timezone

    try:
        user_id, role = _require_authenticated_user()
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 401
    if role not in ("admin", "approver"):
        return jsonify({"error": "Forbidden: admin or approver role required to approve cleaning fixes."}), 403

    with sqlite3.connect(DATASET_DB_PATH) as conn:
        row = conn.execute(
            "SELECT owner, path, filename, version FROM datasets WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
    if not row:
        return jsonify({"error": f"Dataset '{dataset_id}' not found."}), 404
    owner, path_str, filename, source_version = row

    # Separation of duties: dataset owner cannot self-approve fixes on their own dataset
    if owner == user_id:
        return jsonify({"error": "Separation of duties violation: dataset owner cannot approve their own cleaning fixes."}), 403

    payload = request.get_json(silent=True) or {}
    approved_fix_ids = [str(fid).strip() for fid in (payload.get("approved_fix_ids") or []) if str(fid).strip()]
    rejected_fix_ids = [str(fid).strip() for fid in (payload.get("rejected_fix_ids") or []) if str(fid).strip()]
    fix_values = payload.get("fix_values") or {}
    if not isinstance(fix_values, dict):
        return jsonify({"error": "fix_values must be an object mapping fix_id to value."}), 400
    if not approved_fix_ids and not rejected_fix_ids:
        return jsonify({"error": "Provide at least one approved_fix_ids or rejected_fix_ids entry."}), 400

    ds = DatasetLoader().load(Path(path_str))
    initial = run_cleaning_pipeline(ds.rows)
    updated = apply_approved_fixes(
        initial,
        approved_fix_ids=approved_fix_ids,
        fix_values=fix_values,
        approved_by=user_id,
    )

    new_dataset_id: str = dataset_id
    new_version = int(source_version)
    new_checksum = updated.dataset_checksum
    ts = datetime.now(timezone.utc).isoformat()
    audit_entries = []

    if approved_fix_ids:
        new_dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
        clean_name = secure_filename(f"cleaned_{filename}")
        if not clean_name.lower().endswith(".csv"):
            clean_name = f"{clean_name}.csv"
        dest = safe_upload_path(UPLOAD_DIR, f"{new_dataset_id}_{clean_name}")
        cols = sorted({k for r in updated.cleaned_rows for k in r.keys()}) if updated.cleaned_rows else list(ds.columns)
        with dest.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            for r in updated.cleaned_rows:
                writer.writerow({k: sanitize_csv_cell(r.get(k, "")) for k in cols})
        new_checksum = DatasetStorage.compute_checksum(dest)
        try:
            with sqlite3.connect(DATASET_DB_PATH) as conn:
                prev_ver = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM datasets WHERE owner = ? AND filename = ?",
                    (owner, filename),
                ).fetchone()[0]
                new_version = int(prev_ver) + 1
                conn.execute(
                    "INSERT INTO datasets (dataset_id, owner, path, filename, version, checksum) VALUES (?, ?, ?, ?, ?, ?)",
                    (new_dataset_id, owner, str(dest), filename, new_version, new_checksum),
                )
                for fid in approved_fix_ids:
                    conn.execute(
                        """
                        INSERT INTO cleaning_fix_audit
                        (dataset_id, source_version, new_dataset_id, new_version, fix_id, decision,
                         requested_by, decided_by, approver_role, checksum, timestamp)
                        VALUES (?, ?, ?, ?, ?, 'approved', ?, ?, ?, ?, ?)
                        """,
                        (dataset_id, int(source_version), new_dataset_id, new_version, fid, owner, user_id, role, new_checksum, ts),
                    )
                    audit_entries.append({"fix_id": fid, "decision": "approved", "decided_by": user_id, "new_version": new_version})
                for fid in rejected_fix_ids:
                    conn.execute(
                        """
                        INSERT INTO cleaning_fix_audit
                        (dataset_id, source_version, new_dataset_id, new_version, fix_id, decision,
                         requested_by, decided_by, approver_role, checksum, timestamp)
                        VALUES (?, ?, NULL, NULL, ?, 'rejected', ?, ?, ?, ?, ?)
                        """,
                        (dataset_id, int(source_version), fid, owner, user_id, role, updated.dataset_checksum, ts),
                    )
                    audit_entries.append({"fix_id": fid, "decision": "rejected", "decided_by": user_id})
        except Exception:
            dest.unlink(missing_ok=True)
            raise
    else:
        with sqlite3.connect(DATASET_DB_PATH) as conn:
            for fid in rejected_fix_ids:
                conn.execute(
                    """
                    INSERT INTO cleaning_fix_audit
                    (dataset_id, source_version, new_dataset_id, new_version, fix_id, decision,
                     requested_by, decided_by, approver_role, checksum, timestamp)
                    VALUES (?, ?, NULL, NULL, ?, 'rejected', ?, ?, ?, ?, ?)
                    """,
                    (dataset_id, int(source_version), fid, owner, user_id, role, updated.dataset_checksum, ts),
                )
                audit_entries.append({"fix_id": fid, "decision": "rejected", "decided_by": user_id})

    return jsonify({
        "source_dataset_id": dataset_id,
        "source_version": int(source_version),
        "new_dataset_id": new_dataset_id if approved_fix_ids else None,
        "new_version": new_version if approved_fix_ids else None,
        "checksum": new_checksum,
        "cleaning_summary": updated.quality_summary,
        "audit_entries": audit_entries,
    }), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
