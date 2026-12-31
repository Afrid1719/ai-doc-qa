import sqlite3
from collections.abc import Iterator

import pytest

from ai_doc_qa.db import FEEDBACK_INSERT_QUERY, connect_db, init_db, log_llm_request


@pytest.fixture
def db_conn() -> Iterator[sqlite3.Connection]:
    conn = connect_db(":memory:")
    init_db(conn)
    try:
        yield conn  # handed to the test function
    finally:
        conn.close()


def test_log_and_read_llm_request(db_conn: sqlite3.Connection) -> None:
    inserted_id = log_llm_request(
        db_conn,
        provider="ollama",
        model="qwen3:4b-instruct",
        prompt="Hi",
        response="Hello!!",
        input_tokens=24,
        output_tokens=33,
        latency_ms=2134.22,
        cost_usd=0.0,
        status="ok",
    )

    assert inserted_id == 1

    res = db_conn.execute("SELECT * from llm_requests ORDER BY id").fetchall()

    row = dict(res[0])

    assert row["provider"] == "ollama"
    assert row["model"] == "qwen3:4b-instruct"
    assert row["prompt"] == "Hi"
    assert row["response"] == "Hello!!"
    assert row["input_tokens"] == 24
    assert row["output_tokens"] == 33
    assert row["latency_ms"] == 2134.22
    assert row["cost_usd"] == 0.0
    assert row["status"] == "ok"


def test_invalid_status_raises(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
        log_llm_request(
            db_conn,
            provider="ollama",
            model="qwen3:4b-instruct",
            prompt="Hi",
            response="Hello!!",
            input_tokens=24,
            output_tokens=33,
            latency_ms=2134.22,
            cost_usd=0.0,
            status="pending",  # type: ignore
        )


def test_foreign_key_enforced(db_conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        db_conn.execute(
            FEEDBACK_INSERT_QUERY,
            (999, "2026-12-25T16:10:53.999367", -1, "Invalid request"),
        )
