import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    latency_ms REAL,
    cost_usd REAL,
    status TEXT NOT NULL,
    error_message TEXT,
    CHECK (status IN ('ok', 'error')),
    CHECK (length(trim(model)) > 0)
);

CREATE TABLE IF NOT EXISTS request_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    score INTEGER NOT NULL,
    comment TEXT,
    CHECK (score IN (-1, 1)),
    FOREIGN KEY (request_id) REFERENCES llm_requests(id)
);

CREATE INDEX IF NOT EXISTS idx_llm_requests_created_at ON llm_requests(created_at);
CREATE INDEX IF NOT EXISTS idx_request_feedback_request_id ON request_feedback(request_id);
"""

LLM_REQUESTS_INSERT_QUERY = """
INSERT INTO llm_requests (created_at, provider, model, prompt, response,
    input_tokens, output_tokens, latency_ms, cost_usd, status, error_message)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

FEEDBACK_INSERT_QUERY = """
INSERT INTO request_feedback (request_id, created_at, score, comment)
    VALUES (?, ?, ?, ?)
"""


def connect_db(db_path: str) -> sqlite3.Connection:
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def log_llm_request(
    conn: sqlite3.Connection,
    *,
    provider: str,
    model: str,
    prompt: str,
    status: Literal["ok", "error"],
    response: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_ms: float | None = None,
    cost_usd: float | None = None,
    error_message: str | None = None,
) -> int:

    created_at = datetime.now(UTC).isoformat()

    with conn:
        cursor = conn.execute(
            LLM_REQUESTS_INSERT_QUERY,
            (
                created_at,
                provider,
                model,
                prompt,
                response,
                input_tokens,
                output_tokens,
                latency_ms,
                cost_usd,
                status,
                error_message,
            ),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("Insert did not return a row ID")
        return cursor.lastrowid
