import asyncio
import json
import random
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from ai_doc_qa.db import log_llm_request

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class LLMResult:
    text: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    request_id: int


class QAResponse(BaseModel):
    answer: str = Field(min_length=1, description="clear concise answer")
    confidence: Literal["high", "medium", "low"] = Field(
        description="model's self-reported confidence"
    )
    citations: list[str] = Field(
        description="source snippets or names; empty list if none provided"
    )


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


def backoff_delay(attempt: int, base_delay: float = 0.5) -> float:
    return (
        0.0
        if base_delay <= 0.0
        else (base_delay * (2**attempt) + random.uniform(0, 0.25))
    )


async def call_ollama_chat(
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    *,
    model: str,
    prompt: str,
    response_format: dict[str, Any] | None = None,
    system_prompt: str = "Answer clearly and concisely.",
    temperature: float = 0.0,
    max_retries: int = 2,
    base_delay: float = 0.5,
) -> LLMResult:
    if max_retries < 0:
        raise ValueError("Max retries cannot be negative")

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }

    if response_format is not None:
        payload["format"] = response_format

    start = time.perf_counter()

    for attempt in range(max_retries + 1):
        try:
            res = await client.post("/api/chat", json=payload)
            res.raise_for_status()
            data = res.json()
            latency_ms = (time.perf_counter() - start) * 1000
            request_id = log_llm_request(
                conn=conn,
                provider="ollama",
                model=model,
                prompt=prompt,
                response=data["message"]["content"],
                status="ok",
                input_tokens=data.get("prompt_eval_count"),
                output_tokens=data.get("eval_count"),
                cost_usd=0.0,
                latency_ms=latency_ms,
            )
            return LLMResult(
                text=data["message"]["content"],
                provider="ollama",
                model=model,
                input_tokens=data.get("prompt_eval_count"),
                output_tokens=data.get("eval_count"),
                latency_ms=latency_ms,
                request_id=request_id,
            )
        except (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.HTTPStatusError,
        ) as exc:
            if attempt < max_retries and is_retryable(exc):
                await asyncio.sleep(backoff_delay(attempt, base_delay))
                continue

            elapsed_ms = (time.perf_counter() - start) * 1000
            log_llm_request(
                conn=conn,
                provider="ollama",
                model=model,
                prompt=prompt,
                response=None,
                status="error",
                error_message=str(exc),
                input_tokens=None,
                output_tokens=None,
                cost_usd=0.0,
                latency_ms=elapsed_ms,
            )
            raise
    raise RuntimeError("Retry loop exited without returning or raising")


async def call_ollama_structured[T: BaseModel](
    client: httpx.AsyncClient,
    conn: sqlite3.Connection,
    *,
    model: str,
    prompt: str,
    response_model: type[T],
    system_prompt: str = "Answer clearly and concisely.",
    temperature: float = 0.0,
    max_retries: int = 2,
    base_delay: float = 0.5,
) -> tuple[T, LLMResult]:
    schema = response_model.model_json_schema()
    full_system_prompt = f"{system_prompt}\n\nRespond strictly as JSON matching this schema: {json.dumps(schema)}"

    result = await call_ollama_chat(
        client=client,
        conn=conn,
        model=model,
        prompt=prompt,
        response_format=schema,
        system_prompt=full_system_prompt,
        temperature=temperature,
        max_retries=max_retries,
        base_delay=base_delay,
    )

    parsed = response_model.model_validate_json(result.text)

    return (parsed, result)
