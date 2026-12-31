import asyncio
import json
import sqlite3
from collections.abc import Iterator

import httpx
import pytest

from ai_doc_qa.db import connect_db, init_db
from ai_doc_qa.llm import LLMResult, call_ollama_chat


@pytest.fixture
def db_conn() -> Iterator[sqlite3.Connection]:
    conn = connect_db(":memory:")
    init_db(conn)
    try:
        yield conn  # handed to the test function
    finally:
        conn.close()


def fake_ollama_ok(
    content: str, prompt_tokens: int = 10, eval_tokens: int = 5
) -> dict[str, object]:
    return {
        "model": "qwen3:4b-instruct",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "prompt_eval_count": prompt_tokens,
        "eval_count": eval_tokens,
    }


def test_call_ollama_chat_success(db_conn: sqlite3.Connection) -> None:
    # 1. Arrange
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["stream"] is False
        assert body["model"] == "qwen3:4b-instruct"
        assert body["messages"][1] == {"role": "user", "content": "What is RAG?"}

        return httpx.Response(200, json=fake_ollama_ok("RAG retrieves docs."))

    # 2. Act: plug MockTransport into AsyncClient and call your real function
    async def run() -> LLMResult:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="http://localhost:11434", transport=transport
        ) as client:
            return await call_ollama_chat(
                client=client,
                conn=db_conn,
                model="qwen3:4b-instruct",
                prompt="What is RAG?",
                base_delay=0.0,
            )

    result = asyncio.run(run())

    # 3. Assert (return value): verify the parsed LLMResult
    assert result.text == "RAG retrieves docs."
    assert result.provider == "ollama"
    assert result.model == "qwen3:4b-instruct"
    assert result.input_tokens == 10
    assert result.output_tokens == 5
    assert result.request_id == 1

    # 4. Assert (side effect): verify what got written to SQLite
    rows = db_conn.execute("SELECT * FROM llm_requests ORDER BY id").fetchall()
    assert len(rows) == 1
    row = dict(rows[0])
    assert row["status"] == "ok"
    assert row["prompt"] == "What is RAG?"
    assert row["response"] == "RAG retrieves docs."
    assert row["cost_usd"] == 0.0
    assert row["error_message"] is None
    assert row["created_at"]


def test_call_ollama_chat_retries_on_503_then_succeeds(
    db_conn: sqlite3.Connection,
) -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json=fake_ollama_ok("Recovered"))

    async def run() -> LLMResult:
        transport = httpx.MockTransport(handler=handler)
        async with httpx.AsyncClient(
            base_url="http://localhost:11434", transport=transport
        ) as client:
            return await call_ollama_chat(
                client=client,
                conn=db_conn,
                model="qwen3:4b-instruct",
                prompt="What happened?",
                base_delay=0.0,
                max_retries=2,
            )

    result = asyncio.run(run())

    assert attempts == 2
    assert result.text == "Recovered"

    rows = db_conn.execute("SELECT * FROM llm_requests ORDER BY id").fetchall()
    assert len(rows) == 1
    row = dict(rows[0])
    assert row["status"] == "ok"
    assert row["error_message"] is None
    assert row["request_id"] == 1
