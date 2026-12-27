"""Offline administrator assignment of the quarantined pre-account workspace.

Preview: python -m backend.ownership --db data/taskmint.sqlite3 --email owner@example.org
Apply the reviewed target with the same arguments and --apply, while the server is stopped.
This tool requires OS access to the database. There is deliberately no HTTP claim endpoint.
"""
import argparse
import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from backend.store import Store, now


def assign_legacy(path, email, *, apply=False):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("Database does not exist; check --db before assigning ownership.")
    store = Store(path)
    # The supervisor's existing OS lock prevents migration while HTTP/worker writes run.
    lock = store.acquire_supervisor() if apply else None
    try:
        with store.conn() as db:
            user = db.execute("SELECT id,email FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
            if user is None:
                raise ValueError("The named owner must already be registered on this database.")
            exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='legacy_ownership_assignment'").fetchone()
            previous = db.execute("SELECT * FROM legacy_ownership_assignment WHERE singleton=1").fetchone() if exists else None
            if previous and previous["owner"] != user["id"]:
                raise ValueError("Legacy workspace is already assigned to a different owner; reassignment is refused.")
            counts = {table: db.execute(f"SELECT COUNT(*) FROM {table} WHERE owner IS NULL").fetchone()[0]
                      for table in ("artifacts", "runs")}
            result = {"owner": user["id"], "email": user["email"], **counts,
                      "applied": False, "already_assigned": previous is not None}
            if not apply or previous:
                return result
            # No live server can change the snapshot while this process owns its lock.
            backup = path.with_name(path.stem + ".before-ownership-" + uuid4().hex[:12] + ".sqlite3")
            with sqlite3.connect(backup) as target:
                db.backup(target)
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS legacy_ownership_assignment (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                owner TEXT NOT NULL REFERENCES users(id), email TEXT NOT NULL,
                assigned_at TEXT NOT NULL, backup TEXT NOT NULL
            )""")
            for table in ("holdouts", "proof_rows"):
                db.execute(f"""UPDATE {table} SET owner=? WHERE owner='' AND run IN
                    (SELECT id FROM runs WHERE owner IS NULL)""", (user["id"],))
            for table in ("artifacts", "runs"):
                db.execute(f"UPDATE {table} SET owner=? WHERE owner IS NULL", (user["id"],))
            db.execute("INSERT INTO legacy_ownership_assignment VALUES (1,?,?,?,?)",
                       (user["id"], user["email"], now(), str(backup)))
            return {**result, "applied": True, "backup": str(backup)}
    finally:
        if lock:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--email", required=True, help="Existing account explicitly selected by the local administrator")
    parser.add_argument("--apply", action="store_true", help="Assign after checking the preview; requires a stopped server")
    args = parser.parse_args()
    try:
        result = assign_legacy(args.db, args.email, apply=args.apply)
    except (ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, str(exc) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
