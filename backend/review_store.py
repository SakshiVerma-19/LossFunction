"""
Persistent SQLite review-decision store (replaces in-memory `review_decisions` dict).

Schema:
    review_decisions(
        tx_id      TEXT PRIMARY KEY,         -- transaction identifier
        decision   TEXT NOT NULL,            -- normalized verdict: 'Allowed' | 'Held'
        action     TEXT NOT NULL,            -- raw analyst action:  'Allow'   | 'Hold'
        reviewer   TEXT NOT NULL,
        created_at TEXT NOT NULL,            -- ISO-8601 UTC timestamp
        updated_at TEXT NOT NULL             -- ISO-8601 UTC timestamp
    )

Safe for FastAPI's sync threadpool: a NEW short-lived connection is opened per
operation (no shared connection across threads); WAL journal mode + busy timeout
for concurrent reads/writes.
"""

import os
import sqlite3
import threading
from datetime import datetime, timezone

_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'review_decisions.db'
)

_init_lock = threading.Lock()
_initialized_paths = set()

SCHEMA = """
CREATE TABLE IF NOT EXISTS review_decisions (
    tx_id      TEXT PRIMARY KEY,
    decision   TEXT NOT NULL CHECK (decision IN ('Allowed', 'Held')),
    action     TEXT NOT NULL CHECK (action IN ('Allow', 'Hold')),
    reviewer   TEXT NOT NULL DEFAULT 'RiskOps_Analyst_01',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_review_decision ON review_decisions(decision);
CREATE INDEX IF NOT EXISTS idx_review_updated  ON review_decisions(updated_at);
"""

# Normalization compatible with previous in-memory values ("Allowed"/"Held"/"Allow"/"Hold")
_ALLOWED_ALIASES = {"allow", "allowed"}
_HELD_ALIASES = {"hold", "held"}


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def db_path() -> str:
    return os.environ.get("REVIEW_DECISIONS_DB", _DEFAULT_DB_PATH)


def _connect(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(path: str = None) -> str:
    """Create table + indexes once per DB path. Returns resolved path."""
    p = path or db_path()
    with _init_lock:
        if p in _initialized_paths:
            return p
        conn = _connect(p)
        try:
            with conn:
                conn.executescript(SCHEMA)
            _initialized_paths.add(p)
        finally:
            conn.close()
    return p


def upsert_decision(tx_id: str, action: str, reviewer: str = "RiskOps_Analyst_01", path: str = None) -> dict:
    """
    Insert or replace an analyst verdict.
    action: 'Allow' | 'Hold' (normalized); decision stored normalized 'Allowed'|'Held'.
    """
    if action not in ("Allow", "Hold"):
        raise ValueError("action must be 'Allow' or 'Hold'")
    p = init_db(path)
    now = _utcnow_iso()
    decision = "Allowed" if action == "Allow" else "Held"
    conn = _connect(p)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO review_decisions (tx_id, decision, action, reviewer, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(tx_id) DO UPDATE SET
                    decision   = excluded.decision,
                    action     = excluded.action,
                    reviewer   = excluded.reviewer,
                    updated_at = excluded.updated_at
                """,
                (tx_id, decision, action, reviewer, now, now),
            )
    finally:
        conn.close()
    return {"tx_id": tx_id, "decision": decision, "action": action, "reviewer": reviewer, "updated_at": now}


def get_decision(tx_id: str, path: str = None) -> str | None:
    """Return normalized 'Allowed'/'Held' for tx_id, or None."""
    p = init_db(path)
    conn = _connect(p)
    try:
        row = conn.execute("SELECT decision FROM review_decisions WHERE tx_id = ?", (tx_id,)).fetchone()
    finally:
        conn.close()
    return row["decision"] if row else None


def get_all_decisions(path: str = None) -> dict:
    """Return {tx_id: 'Allowed'|'Held'} for all stored verdicts."""
    p = init_db(path)
    conn = _connect(p)
    try:
        rows = conn.execute("SELECT tx_id, decision FROM review_decisions").fetchall()
    finally:
        conn.close()
    return {r["tx_id"]: r["decision"] for r in rows}


def count_decisions(path: str = None) -> int:
    p = init_db(path)
    conn = _connect(p)
    try:
        (n,) = conn.execute("SELECT COUNT(*) FROM review_decisions").fetchone()
    finally:
        conn.close()
    return int(n)


def normalize_decision(raw) -> str | None:
    """Backwards-compatible normalization of legacy in-memory values."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in _ALLOWED_ALIASES:
        return "Allowed"
    if s in _HELD_ALIASES:
        return "Held"
    return None
