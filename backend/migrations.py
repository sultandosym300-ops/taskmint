"""Incremental schema migration. Existing artifacts and results retain their IDs."""
import sqlite3

AUTH_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password TEXT NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    hash TEXT PRIMARY KEY, user TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    csrf TEXT NOT NULL, expires REAL NOT NULL, created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS user_sessions ON sessions(user);
CREATE TABLE IF NOT EXISTS auth_attempts (
    key TEXT NOT NULL, at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS attempt_time ON auth_attempts(key, at);
CREATE TABLE IF NOT EXISTS migrations (
    version INTEGER PRIMARY KEY, applied TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def migrate(db: sqlite3.Connection):
    db.executescript(AUTH_SCHEMA)
    if db.execute("SELECT 1 FROM migrations WHERE version=2").fetchone():
        return
    db.execute("BEGIN IMMEDIATE")
    for table in ("artifacts", "runs"):
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        if "owner" not in columns:
            db.execute(f"ALTER TABLE {table} ADD COLUMN owner TEXT REFERENCES users(id)")
        db.execute(f"CREATE INDEX IF NOT EXISTS {table}_owner ON {table}(owner)")
    for table, key in (("holdouts", "fingerprint"), ("proof_rows", "key")):
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        if "owner" not in columns:
            db.execute(f"ALTER TABLE {table} RENAME TO {table}_v1")
            db.execute(f"""CREATE TABLE {table} (
                {key} TEXT NOT NULL, run TEXT NOT NULL REFERENCES runs(id),
                owner TEXT NOT NULL DEFAULT '', PRIMARY KEY(owner, {key})
            )""")
            db.execute(f"INSERT INTO {table} ({key},run) SELECT {key},run FROM {table}_v1")
            db.execute(f"DROP TABLE {table}_v1")
    db.execute("INSERT INTO migrations(version) VALUES (2)")
