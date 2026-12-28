"""Narrow, one-use evaluator API. Run only as the dedicated evaluator UID."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import sqlite3
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(os.environ.get("TASKMINT_EVALUATOR_ROOT", "/var/lib/taskmint-evaluator"))
DB = ROOT / "evaluator.sqlite3"
DATA = ROOT / "holdouts"
@asynccontextmanager
async def lifespan(_app):
    startup()
    yield


app = FastAPI(title="TaskMint Independent Evaluator", docs_url=None, redoc_url=None, lifespan=lifespan)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else canonical(value).encode()).hexdigest()


def result_signature(authorization_token, result):
    encoded = canonical(result).encode()
    return hmac.new(authorization_token.encode(), b"taskmint-evaluator-result-v1:" + encoded,
                    hashlib.sha256).hexdigest()


def connect():
    db = sqlite3.connect(DB, timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    return db


def initialize():
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    DATA.mkdir(mode=0o700, exist_ok=True)
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS grants(
          token_sha256 TEXT PRIMARY KEY, session_id TEXT NOT NULL, owner_id TEXT NOT NULL,
          experiment_id TEXT NOT NULL, attempt_id TEXT NOT NULL, protocol_sha256 TEXT NOT NULL,
          dataset_id TEXT NOT NULL, dataset_sha256 TEXT NOT NULL, split_sha256 TEXT NOT NULL,
          artifact_sha256 TEXT NOT NULL, purpose TEXT NOT NULL,
          expires_at INTEGER NOT NULL, cancelled INTEGER NOT NULL DEFAULT 0 CHECK(cancelled IN (0,1)));
        CREATE TABLE IF NOT EXISTS evaluations(
          token_sha256 TEXT PRIMARY KEY REFERENCES grants(token_sha256), request_sha256 TEXT NOT NULL,
          artifact_sha256 TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN ('RUNNING','SEALED','FAILED')),
          result_json TEXT, result_sha256 TEXT, created_at INTEGER NOT NULL, sealed_at INTEGER);
        CREATE UNIQUE INDEX IF NOT EXISTS grants_one_evaluation_identity
          ON grants(session_id,experiment_id,attempt_id,dataset_id,split_sha256,purpose);
        CREATE TABLE IF NOT EXISTS audit(
          seq INTEGER PRIMARY KEY, token_sha256 TEXT NOT NULL, event TEXT NOT NULL,
          detail_json TEXT NOT NULL, created_at INTEGER NOT NULL, sha256 TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS evaluator_audit_no_update BEFORE UPDATE ON audit
          BEGIN SELECT RAISE(ABORT,'evaluator audit is append-only'); END;
        CREATE TRIGGER IF NOT EXISTS evaluator_audit_no_delete BEFORE DELETE ON audit
          BEGIN SELECT RAISE(ABORT,'evaluator audit is append-only'); END;
        CREATE TRIGGER IF NOT EXISTS eval_sealed_no_update BEFORE UPDATE ON evaluations
          WHEN OLD.state='SEALED' BEGIN SELECT RAISE(ABORT,'sealed evaluation immutable'); END;
        CREATE TRIGGER IF NOT EXISTS eval_sealed_no_delete BEFORE DELETE ON evaluations
          WHEN OLD.state='SEALED' BEGIN SELECT RAISE(ABORT,'sealed evaluation immutable'); END;
        """)
        columns = {row["name"] for row in db.execute("PRAGMA table_info(grants)")}
        if "dataset_sha256" not in columns:
            raise RuntimeError("Evaluator database schema is outdated; preserve the database and perform an explicit migration")
    DB.chmod(0o600)


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=128)
    owner_id: str = Field(min_length=1, max_length=128)
    experiment_id: str = Field(min_length=1, max_length=128)
    attempt_id: str = Field(min_length=1, max_length=128)
    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_id: str = Field(min_length=1, max_length=128)
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact: dict
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    purpose: str = Field(pattern=r"^(confirmatory|benchmark_holdout)$")
    expires_at: int
    authorization_token: str = Field(min_length=32, max_length=256)


class ControllerGrantRequest(BaseModel):
    """Narrow grant request accepted only from the trusted controller."""
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=128)
    owner_id: str = Field(min_length=1, max_length=128)
    experiment_id: str = Field(min_length=1, max_length=128)
    attempt_id: str = Field(min_length=1, max_length=128)
    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    purpose: str = Field(pattern=r"^(confirmatory|benchmark_holdout)$")
    ttl_seconds: int = Field(default=900, ge=30, le=86400)


class ControllerHoldoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    task: str = Field(pattern=r"^(classification|regression)$")
    classes: int = Field(ge=0, le=1000)
    target_mean: float
    target_scale: float = Field(gt=0)
    x: list[list[float]] = Field(min_length=1, max_length=200000)
    y: list[float] = Field(min_length=1, max_length=200000)


def _audit(db, token_hash, event, detail):
    encoded = canonical(detail)
    db.execute("INSERT INTO audit(token_sha256,event,detail_json,created_at,sha256) VALUES(?,?,?,?,?)",
               (token_hash, event, encoded, int(time.time()), digest(encoded.encode())))


def _verify_model(artifact):
    if len(canonical(artifact).encode()) > 8_000_000:
        raise ValueError("Model artifact exceeds evaluator request limit")
    if set(artifact) - {"format", "hidden_activation", "weights", "biases", "classes", "target_mean", "target_scale", "temperature"}:
        raise ValueError("Unknown artifact fields")
    if artifact.get("format") != "taskmint.benchmark-mlp/1" or artifact.get("hidden_activation") != "relu":
        raise ValueError("Unsupported model artifact format")
    weights, biases = artifact.get("weights"), artifact.get("biases")
    if not isinstance(weights, list) or len(weights) < 2 or len(weights) > 4 or not isinstance(biases, list) or len(weights) != len(biases):
        raise ValueError("Malformed model layers")
    matrices, offsets = [], []
    previous = None
    params = 0
    for w, b in zip(weights, biases):
        matrix, offset = np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if matrix.ndim != 2 or offset.ndim != 1 or matrix.shape[1] != len(offset) or (previous is not None and matrix.shape[0] != previous):
            raise ValueError("Inconsistent model dimensions")
        params += matrix.size + offset.size
        if params > 200_000 or not np.isfinite(matrix).all() or not np.isfinite(offset).all():
            raise ValueError("Model exceeds evaluator bounds or contains nonfinite weights")
        matrices.append(matrix); offsets.append(offset); previous = matrix.shape[1]
    return matrices, offsets


def _predict(artifact, x, task, classes, target_mean, target_scale):
    weights, biases = _verify_model(artifact)
    if weights[0].shape[0] != x.shape[1]:
        raise ValueError("Artifact feature count does not match holdout")
    z = x
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        z = z @ weight + bias
        if index < len(weights) - 1:
            z = np.maximum(z, 0)
    if task == "regression":
        if z.shape[1] != 1 or not math.isfinite(target_scale) or target_scale <= 0:
            raise ValueError("Invalid regression output")
        return (z[:, 0] * target_scale + target_mean).astype(np.float64)
    if task != "classification" or classes < 2:
        raise ValueError("Unsupported holdout task")
    if z.shape[1] == 1 and classes == 2:
        p = 1. / (1. + np.exp(-np.clip(z[:, 0], -40, 40)))
        return np.column_stack((1. - p, p))
    if z.shape[1] != classes:
        raise ValueError("Classification output count does not match classes")
    temperature = float(artifact.get("temperature", 1.0))
    if not math.isfinite(temperature) or not .05 <= temperature <= 20:
        raise ValueError("Invalid calibration temperature")
    z = z / temperature
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    return p


def _score(y, predictions, task):
    if task == "regression":
        err = predictions - y
        return {"metric": "mae", "value": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))), "n": int(len(y))}
    labels = y.astype(int)
    return {"metric": "log_loss", "value": float(-np.log(np.clip(predictions[np.arange(len(y)), labels], 1e-15, 1)).mean()),
            "error_rate": float(np.mean(np.argmax(predictions, axis=1) != labels)), "n": int(len(y))}


def startup():
    if not hasattr(os, "geteuid") or os.geteuid() != 10003:
        raise RuntimeError("Evaluator must run as dedicated Linux UID 10003")
    initialize()
    assert_storage_permissions()


def assert_storage_permissions():
    for path in (ROOT, DATA):
        info = path.stat()
        if info.st_uid != 10003 or info.st_mode & 0o077:
            raise RuntimeError(f"Protected evaluator path has unsafe owner or permissions: {path}")
    if DB.stat().st_uid != 10003 or DB.stat().st_mode & 0o077:
        raise RuntimeError(f"Protected evaluator ledger has unsafe owner or permissions: {DB}")


@app.get("/health")
def health():
    if not DB.exists():
        raise HTTPException(503, "Evaluator storage is unavailable")
    return {"status": "ready", "service": "taskmint-independent-evaluator"}


def _require_controller(authorization):
    expected = os.environ.get("TASKMINT_EVALUATOR_CONTROLLER_TOKEN", "")
    if len(expected) < 32:
        raise HTTPException(503, "Controller grant issuance is not configured")
    if not authorization.startswith("Bearer ") or not hmac.compare_digest(authorization[7:], expected):
        raise HTTPException(401, "Trusted controller authentication required")


@app.post("/v1/admin/holdouts")
def provision_controller_holdout(request: ControllerHoldoutRequest, authorization: str = Header(default="")):
    """Provision evaluator-owned holdout arrays from the trusted controller."""
    _require_controller(authorization)
    try:
        x = np.asarray(request.x, dtype=np.float64)
        y_input = np.asarray(request.y, dtype=np.float64)
        if (x.ndim != 2 or y_input.ndim != 1 or len(x) != len(y_input) or x.shape[1] < 1 or
                not np.isfinite(x).all() or not np.isfinite(y_input).all() or
                not math.isfinite(request.target_mean) or not math.isfinite(request.target_scale) or
                (request.task == "classification" and
                 (request.classes < 2 or np.any(y_input != np.floor(y_input)) or
                  np.any(y_input < 0) or np.any(y_input >= request.classes))) or
                (request.task == "regression" and request.classes != 0)):
            raise ValueError("Holdout arrays or metadata are inconsistent")
        y = y_input.astype(np.int64) if request.task == "classification" else y_input
        meta = {"dataset_id": request.dataset_id, "dataset_sha256": request.dataset_sha256,
                "task": request.task, "classes": request.classes,
                "target_mean": request.target_mean, "target_scale": request.target_scale}
        encoded_input = canonical({"x": request.x, "y": request.y, "meta": meta}).encode()
        if len(encoded_input) > 32_000_000:
            raise HTTPException(413, "Protected holdout exceeds provisioning limit")
    except HTTPException:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(422, "Holdout arrays or metadata are malformed") from exc

    split_sha = digest(x.astype("<f8").tobytes() + y.astype("<f8").tobytes() + canonical(meta).encode())
    destination = DATA / f"{request.dataset_id}-{split_sha}.npz"
    created = False
    if not destination.exists():
        temporary = DATA / (".incoming-" + secrets.token_hex(12) + ".npz")
        try:
            np.savez_compressed(temporary, x=x, y=y, meta=np.asarray(canonical(meta)))
            temporary.chmod(0o600)
            try:
                os.link(temporary, destination)
                created = True
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
    try:
        with np.load(destination, allow_pickle=False) as archive:
            stored_x = np.asarray(archive["x"], dtype=np.float64)
            stored_y = np.asarray(archive["y"])
            stored_meta = json.loads(str(archive["meta"].item()))
        actual = digest(stored_x.astype("<f8").tobytes() + stored_y.astype("<f8").tobytes() + canonical(stored_meta).encode())
        if actual != split_sha or stored_meta != meta:
            raise ValueError("Stored holdout identity differs from submitted data")
    except (OSError, ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise HTTPException(503, "Protected holdout could not be verified after provisioning") from exc

    audit_key = digest(("holdout:" + request.dataset_id + ":" + split_sha).encode())
    with connect() as db:
        _audit(db, audit_key, "HOLDOUT_PROVISIONED", {"dataset_id": request.dataset_id,
            "dataset_sha256": request.dataset_sha256, "split_sha256": split_sha,
            "rows": int(len(y)), "created": created})
    return JSONResponse(status_code=201 if created else 200,
                        content={"dataset_id": request.dataset_id, "dataset_sha256": request.dataset_sha256,
                                 "split_sha256": split_sha, "rows": int(len(y)), "replayed": not created})


@app.post("/v1/admin/grants", status_code=201)
def create_controller_grant(request: ControllerGrantRequest, authorization: str = Header(default="")):
    """Issue one artifact-scoped capability to the trusted controller only.

    The master token belongs in controller/evaluator service configuration. It
    must never be copied into selection-worker configuration or job payloads.
    """
    _require_controller(authorization)

    token = secrets.token_urlsafe(32)
    token_hash = digest(token.encode())
    expires_at = int(time.time()) + request.ttl_seconds
    values = request.model_dump(exclude={"ttl_seconds"})
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if not (DATA / f"{request.dataset_id}-{request.split_sha256}.npz").is_file():
            raise HTTPException(404, "Protected dataset and split identity are not provisioned")
        try:
            db.execute("INSERT INTO grants VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0)",
                       (token_hash, request.session_id, request.owner_id, request.experiment_id,
                        request.attempt_id, request.protocol_sha256, request.dataset_id,
                        request.dataset_sha256, request.split_sha256, request.artifact_sha256,
                        request.purpose, expires_at))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "An evaluation grant already exists for this attempt scope") from None
        _audit(db, token_hash, "AUTHORIZATION_GRANTED", {
            "session_id": request.session_id, "owner_id": request.owner_id,
            "experiment_id": request.experiment_id, "attempt_id": request.attempt_id,
            "dataset_id": request.dataset_id, "dataset_sha256": request.dataset_sha256,
            "split_sha256": request.split_sha256, "artifact_sha256": request.artifact_sha256,
            "purpose": request.purpose, "expires_at": expires_at,
        })
    return {"authorization_token": token, "expires_at": expires_at,
            "scope": values, "replayed": False}


@app.post("/v1/evaluate")
def evaluate(request: EvaluationRequest, authorization: str = Header(default="")):
    # The opaque bearer is a one-use, row-scoped capability minted by the
    # trusted provisioning controller. No evaluator master credential exists
    # in the selection worker or on the network.
    if not authorization.startswith("Bearer ") or not hmac.compare_digest(
            authorization[7:], request.authorization_token):
        raise HTTPException(401, "Invalid evaluator capability")
    body = request.model_dump(exclude={"authorization_token"})
    token_hash = digest(request.authorization_token.encode())
    request_hash = digest(body)
    if digest(request.artifact) != request.artifact_sha256:
        raise HTTPException(422, "Candidate artifact digest mismatch")
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        grant = db.execute("SELECT * FROM grants WHERE token_sha256=?", (token_hash,)).fetchone()
        if not grant:
            raise HTTPException(403, "Unknown evaluation authorization")
        fields = (("session_id", "session_id"), ("owner_id", "owner_id"), ("experiment_id", "experiment_id"),
                  ("attempt_id", "attempt_id"), ("protocol_sha256", "protocol_sha256"), ("dataset_id", "dataset_id"),
                  ("dataset_sha256", "dataset_sha256"),
                  ("split_sha256", "split_sha256"), ("purpose", "purpose"))
        if any(getattr(request, field) != grant[col] for field, col in fields):
            raise HTTPException(403, "Evaluation authorization scope mismatch")
        if request.artifact_sha256 != grant["artifact_sha256"]:
            raise HTTPException(403, "Candidate artifact is outside the authorized evaluation")
        existing = db.execute("SELECT * FROM evaluations WHERE token_sha256=?", (token_hash,)).fetchone()
        if existing:
            # A retry after a lost HTTP response must return the immutable sealed
            # aggregate without reopening protected data. A changed request or
            # an incomplete/failed evaluation is never treated as a replay.
            if existing["state"] == "SEALED" and hmac.compare_digest(existing["request_sha256"], request_hash):
                encoded = existing["result_json"]
                if (not encoded or not existing["result_sha256"] or
                        not hmac.compare_digest(digest(encoded.encode()), existing["result_sha256"])):
                    raise HTTPException(503, "Sealed evaluation integrity verification failed")
                result = json.loads(encoded)
                return {"status": "SEALED", "result": result,
                        "result_sha256": existing["result_sha256"],
                        "result_signature": result_signature(request.authorization_token, result),
                        "replayed": True}
            raise HTTPException(409, "One-use evaluation authorization has already been consumed")
        if request.expires_at < int(time.time()) or request.expires_at != grant["expires_at"] or \
                grant["expires_at"] < int(time.time()) or grant["cancelled"]:
            raise HTTPException(403, "Evaluation authorization expired or cancelled")
        holdout_path = DATA / f"{grant['dataset_id']}-{grant['split_sha256']}.npz"
        try:
            with np.load(holdout_path, allow_pickle=False) as archive:
                x, y = np.asarray(archive["x"], dtype=np.float64), np.asarray(archive["y"])
                meta = json.loads(str(archive["meta"].item()))
        except (OSError, ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile):
            raise HTTPException(503, "Protected holdout is unavailable or damaged")
        if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise HTTPException(503, "Protected holdout arrays are malformed")
        actual_split = digest(x.astype("<f8").tobytes() + y.astype("<f8").tobytes() + canonical(meta).encode())
        if (actual_split != grant["split_sha256"] or meta.get("dataset_id") != grant["dataset_id"] or
                meta.get("dataset_sha256") != grant["dataset_sha256"]):
            raise HTTPException(503, "Protected holdout identity verification failed")
        db.execute("INSERT INTO evaluations VALUES(?,?,?,'RUNNING',NULL,NULL,?,NULL)",
                   (token_hash, request_hash, request.artifact_sha256, int(time.time())))
        _audit(db, token_hash, "EVALUATION_STARTED", {"artifact_sha256": request.artifact_sha256, "attempt_id": request.attempt_id})
        try:
            predicted = _predict(request.artifact, x, meta["task"], int(meta["classes"]), float(meta["target_mean"]), float(meta["target_scale"]))
            result = {"status": "EVALUATED", "task": meta["task"], "metrics": _score(y, predicted, meta["task"]),
                      "session_id": grant["session_id"], "owner_id": grant["owner_id"],
                      "experiment_id": grant["experiment_id"],
                      "grant_id": token_hash, "evaluator": "taskmint-independent-evaluator/1",
                      "evaluated_at": int(time.time()),
                      "dataset_id": grant["dataset_id"], "dataset_sha256": grant["dataset_sha256"],
                      "split_sha256": grant["split_sha256"],
                      "artifact_sha256": request.artifact_sha256, "protocol_sha256": grant["protocol_sha256"],
                      "attempt_id": grant["attempt_id"]}
            encoded = canonical(result)
            result_hash = digest(encoded.encode())
            db.execute("UPDATE evaluations SET state='SEALED',result_json=?,result_sha256=?,sealed_at=? WHERE token_sha256=? AND state='RUNNING'",
                       (encoded, result_hash, int(time.time()), token_hash))
            _audit(db, token_hash, "EVALUATION_SEALED", {"result_sha256": result_hash})
            return {"status": "SEALED", "result": result, "result_sha256": result_hash,
                    "result_signature": result_signature(request.authorization_token, result), "replayed": False}
        except Exception:
            db.execute("UPDATE evaluations SET state='FAILED' WHERE token_sha256=? AND state='RUNNING'", (token_hash,))
            _audit(db, token_hash, "EVALUATION_FAILED", {"reason": "evaluation exception"})
            raise


@app.get("/v1/evaluations/status/{attempt_id}")
def evaluation_status(attempt_id: str, authorization: str = Header(default="")):
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "Evaluator capability required")
    token_hash = digest(authorization[7:].encode())
    with connect() as db:
        row = db.execute("SELECT g.attempt_id,g.cancelled,e.state,e.result_json,e.result_sha256 FROM grants g "
                         "LEFT JOIN evaluations e ON e.token_sha256=g.token_sha256 WHERE g.token_sha256=?", (token_hash,)).fetchone()
    if not row or row["attempt_id"] != attempt_id or row["cancelled"]:
        raise HTTPException(403, "Evaluation status is outside the authorized scope")
    if row["state"] != "SEALED":
        return {"status": row["state"] or "NOT_STARTED"}
    if digest(row["result_json"].encode()) != row["result_sha256"]:
        raise HTTPException(503, "Sealed evaluation integrity verification failed")
    with connect() as db:
        _audit(db, token_hash, "SEALED_RESULT_READ", {"attempt_id": attempt_id, "result_sha256": row["result_sha256"]})
    result = json.loads(row["result_json"])
    return {"status": "SEALED", "result": result, "result_sha256": row["result_sha256"],
            "result_signature": result_signature(authorization[7:], result)}
