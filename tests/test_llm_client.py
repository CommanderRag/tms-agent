"""Unit tests for app/llm_client.py using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import Settings
from app.llm_client import LLMError, OpenAICompatibleLLMClient

pytestmark = pytest.mark.asyncio


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "llm_base_url": "https://mock.llm.local/v1",
        "llm_api_key": "test-key",
        "llm_model": "openai/gpt-4o-mini",
        "llm_timeout_seconds": 5.0,
        "llm_cost_per_million_tokens_usd": 10.0,
        "usd_to_inr": 83.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _chat_response(
    content: str,
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    status_code: int = 200,
) -> httpx.Response:
    return httpx.Response(
        status_code,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


async def test_complete_sends_expected_payload_and_tracks_usage() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return _chat_response('{"intent":"reattempt","reply":"Sure!"}', prompt_tokens=120, completion_tokens=30)

    http = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer test-key"},
    )
    client = OpenAICompatibleLLMClient(
        settings=_make_settings(),
        http_client=http,
        retry_backoff_base_seconds=0.0,
    )

    result = await client.complete(system="sys prompt", user="masked user prompt")
    assert result == '{"intent":"reattempt","reply":"Sure!"}'

    assert len(captured) == 1
    req = captured[0]
    assert req.method == "POST"
    assert str(req.url) == "https://mock.llm.local/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer test-key"

    body = json.loads(req.content.decode("utf-8"))
    assert body["model"] == "openai/gpt-4o-mini"
    assert body["temperature"] == 0.1
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"] == [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "masked user prompt"},
    ]

    usage = client.get_usage()
    assert usage["total_calls"] == 1
    assert usage["prompt_tokens"] == 120
    assert usage["completion_tokens"] == 30
    assert usage["total_tokens"] == 150
    expected_cost = 150 * (10.0 / 1_000_000) * 83.0
    assert usage["estimated_cost_inr"] == pytest.approx(expected_cost)

    client.reset_usage()
    assert client.get_usage() == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "total_calls": 0,
        "estimated_cost_inr": 0.0,
    }


async def test_drops_response_format_when_provider_rejects_it() -> None:
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if "response_format" in payload:
            return httpx.Response(400, text="Unsupported parameter: response_format")
        return _chat_response('{"intent":"redirect"}')

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleLLMClient(
        settings=_make_settings(),
        http_client=http,
        retry_backoff_base_seconds=0.0,
    )

    out1 = await client.complete(system="s", user="u1")
    out2 = await client.complete(system="s", user="u2")

    assert out1 == '{"intent":"redirect"}'
    assert out2 == '{"intent":"redirect"}'
    assert len(seen_payloads) == 3
    assert "response_format" in seen_payloads[0]
    assert "response_format" not in seen_payloads[1]
    assert "response_format" not in seen_payloads[2]


async def test_retries_transient_503_then_succeeds() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="temporarily unavailable")
        return _chat_response('{"intent":"ok"}')

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleLLMClient(
        settings=_make_settings(),
        http_client=http,
        max_retries=2,
        retry_backoff_base_seconds=0.0,
    )

    out = await client.complete(system="s", user="u")
    assert out == '{"intent":"ok"}'
    assert attempts == 2
    assert client.get_usage()["total_calls"] == 1


async def test_raises_llm_error_when_retries_exhausted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleLLMClient(
        settings=_make_settings(),
        http_client=http,
        max_retries=1,
        retry_backoff_base_seconds=0.0,
    )

    with pytest.raises(LLMError):
        await client.complete(system="s", user="u")