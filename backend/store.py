"""Local persistence with atomic job transitions and test set consumption."""
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path, owner=None):
        self.path = Path(path).resolve()
        self.owner = owner

    def scoped(self, owner):
        return Store(self.path, owner)

    def scope(self, column="owner"):
        return (f" AND {column}=?", (self.owner,)) if self.owner else ("", ())

    @contextmanager
    def conn(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def setup(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
                sha TEXT NOT NULL, metadata TEXT NOT NULL, payload BLOB NOT NULL, created TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, model TEXT NOT NULL REFERENCES artifacts(id),
                dataset TEXT NOT NULL REFERENCES artifacts(id), fingerprint TEXT NOT NULL,
                state TEXT NOT NULL, config TEXT NOT NULL, progress TEXT NOT NULL DEFAULT '{}',
                report TEXT, error TEXT, created TEXT NOT NULL, updated TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id), at TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS event_run ON events (run,seq);
            CREATE TABLE IF NOT EXISTS checkpoints (
                run TEXT REFERENCES runs(id), method TEXT NOT NULL, model TEXT NOT NULL, PRIMARY KEY(run,method)
            );
            CREATE TABLE IF NOT EXISTS holdouts (
                fingerprint TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id)
            );
            CREATE TABLE IF NOT EXISTS proof_rows (
                key TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id)
            );
            CREATE TABLE IF NOT EXISTS memory (
                run TEXT NOT NULL REFERENCES runs(id), method TEXT NOT NULL,
                fingerprint TEXT NOT NULL, entry TEXT NOT NULL, PRIMARY KEY(run,method)
            );
            """)

            from backend.migrations import migrate
            migrate(db)

            from backend.benchmarks import SCHEMA
            db.executescript(SCHEMA)
            from backend.autonomy import SCHEMA as AUTONOMY_SCHEMA
            db.executescript(AUTONOMY_SCHEMA)
            from backend.phase5_schema import PHASE5_SCHEMA
            db.executescript(PHASE5_SCHEMA)

    def acquire_supervisor(self):
        # An OS lock is released when the server exits, even after a hard stop.
        handle = self.path.with_suffix(self.path.suffix + ".lock").open("a+b")
        try:
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                from msvcrt import LK_NBLCK, locking
                locking(handle.fileno(), LK_NBLCK, 1)
            else:
                from fcntl import LOCK_EX, LOCK_NB, flock
                flock(handle.fileno(), LOCK_EX | LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError("Another TaskMint supervisor already owns this database") from exc
        return handle

    def recover(self):
        with self.conn() as db:
            db.execute("UPDATE runs SET state='failed', error=?, updated=? WHERE state='running'",
                       ("Local service restarted during the experiment", now()))

    def artifact(self, kind, name, payload, meta):
        item = {"id": uuid4().hex, "kind": kind, "name": name, "sha": hashlib.sha256(payload).hexdigest(),
                "metadata": meta, "created": now()}
        with self.conn() as db:
            db.execute("INSERT INTO artifacts (id,kind,name,sha,metadata,payload,created,owner) VALUES (?,?,?,?,?,?,?,?)",
                       (item["id"], kind, name, item["sha"], json.dumps(meta), payload, item["created"], self.owner))
        return self.public_artifact(item)

    def get_artifact(self, ident, kind):
        with self.conn() as db:
            clause, params = self.scope()
            row = db.execute("SELECT * FROM artifacts WHERE id=? AND kind=?" + clause, (ident, kind, *params)).fetchone()
        if row is None:
            raise KeyError("Artifact not found")
        return self.unpack(row, "metadata")

    def rename(self, ident, name):
        with self.conn() as db:
            clause, params = self.scope()
            row = db.execute(
                "UPDATE artifacts SET name=? WHERE id=?" + clause + " RETURNING id,kind,name,sha,metadata,created",
                (name, ident, *params)
            ).fetchone()
        if row is None:
            raise KeyError("Artifact not found")
        return self.public_artifact(self.unpack(row, "metadata"))

    def artifacts(self):
        with self.conn() as db:
            clause, params = self.scope()
            return [self.public_artifact(self.unpack(row, "metadata")) for row in db.execute(
                "SELECT id,kind,name,sha,metadata,created FROM artifacts WHERE 1=1" + clause +
                " ORDER BY created DESC LIMIT 100", params
            )]

    @staticmethod
    def public_artifact(item):
        return {**item, "metadata": {key: value for key, value in item["metadata"].items()
                                     if not key.startswith("_")}}

    @staticmethod
    def unpack(row, *columns):
        result = dict(row)
        for column in columns:
            result[column] = json.loads(result[column]) if result[column] else None
        return result

    def create_run(self, model, dataset, config):
        fingerprint = dataset["metadata"]["fingerprint"]
        ident, at = uuid4().hex, now()
        with self.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            if not dataset["metadata"]["synthetic"]:
                consumed = db.execute("SELECT 1 FROM holdouts WHERE fingerprint=? AND owner=?",
                                      (fingerprint, self.owner or "")).fetchone()
                pending = db.execute( "SELECT 1 FROM runs WHERE fingerprint=? AND COALESCE(owner,'')=? AND state IN ('queued','running')",
                                     (fingerprint, self.owner or "")).fetchone()
                keys = json.dumps(dataset["metadata"].get("_holdout_keys", []))
                overlap = db.execute("""SELECT 1 FROM proof_rows
                    WHERE key IN (SELECT value FROM json_each(?)) AND owner=? LIMIT 1""", (keys, self.owner or "")).fetchone()
                pending_overlap = db.execute("""SELECT 1 FROM runs r JOIN artifacts a ON a.id=r.dataset,
                    json_each(a.metadata, '$._holdout_keys') k
                    WHERE r.state IN ('queued','running') AND json_extract(a.metadata, '$.synthetic')=0
                    AND k.value IN (SELECT value FROM json_each(?)) AND COALESCE(r.owner,'')=? LIMIT 1""",
                                              (keys, self.owner or "")).fetchone()
                autonomy_overlap = db.execute('SELECT 1 FROM autonomy_holdouts WHERE owner=? AND key IN (SELECT value FROM json_each(?)) LIMIT 1', (self.owner or '',keys)).fetchone()
                if consumed or pending or overlap or pending_overlap or autonomy_overlap:
                    raise ValueError("Held-out examples overlap an active or consumed holdout. Use fresh labeled examples.")
            if db.execute("SELECT COUNT(*) FROM runs WHERE state='queued'").fetchone()[0] >= 8:
                raise ValueError("The local queue is full")
            db.execute("INSERT INTO runs (id,model,dataset,fingerprint,state,config,created,updated,owner) VALUES (?,?,?,?,?,?,?,?,?)",
                       (ident, model["id"], dataset["id"], fingerprint, "queued", json.dumps(config), at, at, self.owner))
        return self.run(ident)

    def runs(self):
        with self.conn() as db:
            clause, params = self.scope()
            return [self.unpack(row, "config", "progress") for row in db.execute(
                """SELECT id, model, dataset, state, config, progress, error, created, updated
                FROM runs WHERE 1=1""" + clause + " ORDER BY created DESC LIMIT 100", params
            )]

    def run(self, ident, after=0):
        with self.conn() as db:
            clause, params = self.scope()
            row = db.execute("SELECT * FROM runs WHERE id=?" + clause, (ident, *params)).fetchone()
            if row is None:
                raise KeyError("Run not found")
            events = db.execute("SELECT seq,at,payload FROM events WHERE run=? AND seq>? ORDER BY seq LIMIT 500",
                                (ident, after)).fetchall()
        result = self.unpack(row, "config", "progress", "report")
        result["events"] = [{"seq": row["seq"], "at": row["at"], **json.loads(row["payload"])} for row in events]
        if result["report"]:
            candidate = result["report"].pop("candidate", None)
            result["report"]["download_available"] = candidate is not None
        return result

    def claim(self):
        with self.conn() as db:
            row = db.execute("""UPDATE runs SET state='running',updated=? WHERE id=(
                SELECT id FROM runs WHERE state='queued' ORDER BY created LIMIT 1) RETURNING id,config""",
                             (now(),)).fetchone()
            return self.unpack(row, "config") if row else None

    def emit(self, ident, event, fingerprint, synthetic, holdout_keys, memory_entry=None):
        with self.conn() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,progress,owner FROM runs WHERE id=?", (ident,)).fetchone()
            if row["state"] != "running":
                raise InterruptedError("Run is no longer active")
            if event["type"] == "proof" and not synthetic:
                db.execute("INSERT INTO holdouts VALUES (?,?,?)", (fingerprint, ident, row["owner"] or ""))
                db.executemany("INSERT INTO proof_rows VALUES (?,?,?)", ((key, ident, row["owner"] or "") for key in holdout_keys))
            progress = json.loads(row["progress"])
            stage = {"diagnostics": "diagnostics", "trial": "train", "proof": "proof"}.get(event["type"])
            if stage:
                progress["stage"] = stage
            if event["type"] == "trial":
                progress.update({"method": event["method"], "epoch": 0})
            if event["type"] == "epoch":
                progress.update({key: event[key] for key in ("method", "epoch", "loss")})
            db.execute("UPDATE runs SET progress=?, updated=? WHERE id=?", (json.dumps(progress), now(), ident))
            db.execute("INSERT INTO events(run,at,payload) VALUES (?,?,?)", (ident, now(), json.dumps(event)))
            if memory_entry is not None:
                db.execute("INSERT INTO memory VALUES (?,?,?,?)",
                           (ident, memory_entry["method"], fingerprint, json.dumps(memory_entry)))

    def checkpoint(self, ident, method, model):
        with self.conn() as db:
            db.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?,?)", (ident, method, model.model_dump_json()))

    def finish(self, ident, report, entries):
        with self.conn() as db:
            changed = db.execute("UPDATE runs SET state='completed',report=?,updated=? WHERE id=? AND state='running'",
                                 (json.dumps(report, allow_nan=False), now(), ident)).rowcount
            if changed:
                db.executemany("INSERT OR REPLACE INTO memory VALUES (?,?,?,?)",
                               [(ident, item["method"], item["fingerprint"], json.dumps(item)) for item in entries])

    def transition(self, ident, state, error=None):
        with self.conn() as db:
            clause, params = self.scope()
            return bool(db.execute("""UPDATE runs SET state=?,error=?,updated=? WHERE id=?
                        AND state IN ('running','queued')""" + clause, (state, error, now(), ident, *params)).rowcount)

    def memory(self, exclude=None):
        with self.conn() as db:
            clause, params = self.scope("r.owner")
            return [json.loads(row[0]) for row in db.execute(
                """SELECT m.entry FROM memory m JOIN runs r ON r.id=m.run WHERE m.fingerprint != ?""" +
                clause + " ORDER BY m.rowid DESC LIMIT 120", (exclude or "", *params)
            )]

    def candidate(self, ident):
        with self.conn() as db:
            clause, params = self.scope()
            row = db.execute("SELECT report FROM runs WHERE id=? AND state='completed'" + clause, (ident, *params)).fetchone()
        candidate = json.loads(row[0]).get("candidate") if row else None
        if candidate is None:
            raise KeyError("No verified checkpoint for this run")
        return candidate
