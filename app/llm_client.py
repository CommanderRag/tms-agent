"""Production OpenAI-compatible chat-completions client (the prod side of the
:class:`app.agent.LLMClient` protocol).

Talks to any OpenAI-compatible endpoint (OpenRouter by default) over httpx — no
heavyweight SDKs. One :meth:`complete` call POSTs the system + (already PII-masked)
user prompt and returns the model's raw text, which the agent parses into its
intent/slot/reply contract. Cumulative token counters and an estimated INR cost
are tracked so the pilot can report ``₹`` cost per rescued shipment.

Transient failures (timeouts, connection errors, 429, 5xx) are retried with
exponential backoff; when retries are exhausted :class:`LLMError` is raised and
the agent falls back to its canned takeover reply. ``response_format`` is sent
on the first call and transparently dropped for providers that reject it.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

#: Default endpoint (OpenRouter speaks the OpenAI chat-completions dialect).
DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
#: Fallback model when neither the constructor nor settings provide one.
DEFAULT_LLM_MODEL = "openai/gpt-4o-mini"
#: Request timeout used when LLM_TIMEOUT_SECONDS is unset.
DEFAULT_TIMEOUT_SECONDS = 30.0

#: HTTP statuses worth retrying (rate limit + the usual transient 5xx).
_TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})


class LLMError(Exception):
    """A non-recoverable LLM provider failure (after retries, if any)."""


class _ResponseFormatUnsupported(Exception):
    """Internal: the provider rejected the ``response_format`` parameter (400)."""


@dataclass
class UsageTracker:
    """Cumulative counters across every :meth:`complete` call on a client."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_calls: int = 0
    estimated_cost_inr: float = 0.0

    def record(self, prompt_tokens: int, completion_tokens: int, total_tokens: int, cost_inr: float) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += total_tokens
        self.total_calls += 1
        self.estimated_cost_inr += cost_inr

    def summary(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_calls": self.total_calls,
            "estimated_cost_inr": self.estimated_cost_inr,
        }

    def reset(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_calls = 0
        self.estimated_cost_inr = 0.0


class OpenAICompatibleLLMClient:
    """Production :class:`~app.agent.LLMClient` for OpenAI-compatible APIs.

    Parameters
    ----------
    settings:
        Settings instance from :mod:`app.config`. If ``None``, uses
        ``get_settings()`` (cached singleton).
    api_key:
        Explicit API key (overrides ``settings.llm_api_key``).
    model:
        LLM model identifier (e.g. ``"openai/gpt-4o-mini"``). Falls back to
        ``settings.llm_model`` then :data:`DEFAULT_LLM_MODEL`.
    timeout_seconds:
        Per-request timeout in seconds (falls back to ``settings.llm_timeout_seconds``
        then ``DEFAULT_TIMEOUT_SECONDS``).
    http_client:
        Pre-configured ``httpx.AsyncClient`` for dependency injection in tests.
        If provided, ``timeout_seconds`` is ignored.
    max_retries:
        Number of retries for transient errors (timeouts, 429, 5xx). Default 2.
    retry_backoff_base_seconds:
        Base delay in seconds for exponential backoff. Delays are
        ``base * 2 ** attempt``; a value of ``0`` makes retries synchronous.
        Default 0.5s.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        http_client: httpx.AsyncClient | None = None,
        max_retries: int = 2,
        retry_backoff_base_seconds: float = 0.5,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self.api_key = api_key or self._settings.llm_api_key
        self.model = model or self._settings.llm_model or DEFAULT_LLM_MODEL
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_base_seconds = max(0.0, float(retry_backoff_base_seconds))
        self._owns_http = http_client is None

        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else (
                self._settings.llm_timeout_seconds
                if self._settings.llm_timeout_seconds is not None
                else DEFAULT_TIMEOUT_SECONDS
            )
        )
        self.timeout_seconds = effective_timeout
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._http = (
            http_client if http_client is not None else httpx.AsyncClient(timeout=effective_timeout, headers=headers)
        )
        self._usage = UsageTracker()
        #: None = probe on the next call; False = provider rejected it.
        self._json_mode_supported: bool | None = None

    # -- LLMClient protocol --------------------------------------------------

    async def complete(self, *, system: str, user: str) -> str:
        """POST one chat-completions request and return the model's raw text."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.1,
        }
        if self._json_mode_supported is not False:
            payload["response_format"] = {"type": "json_object"}
            try:
                return await self._post_with_retries(payload)
            except _ResponseFormatUnsupported:
                logger.info("LLM provider rejected response_format; disabling JSON mode for this client")
                self._json_mode_supported = False
                payload.pop("response_format", None)
        return await self._post_with_retries(payload)

    @property
    def url(self) -> str:
        """Full chat-completions endpoint URL."""
        base = (self._settings.llm_base_url or DEFAULT_LLM_BASE_URL).rstrip("/")
        return f"{base}/chat/completions"

    async def _post_with_retries(self, payload: dict[str, Any]) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._http.post(self.url, json=payload)
            except httpx.TransportError as exc:  # also covers ConnectTimeout/ReadTimeout
                last_error = exc
                logger.warning("LLM transport error (attempt %d/%d): %r", attempt + 1, self.max_retries + 1, exc)
            else:
                if response.status_code == 200:
                    return self._content_and_usage(response)
                # Provider does not accept JSON mode — probe once, then retry without it.
                if (
                    response.status_code == 400
                    and "response_format" in response.text.lower()
                    and "response_format" in payload
                ):
                    raise _ResponseFormatUnsupported(response.text[:200])
                if response.status_code in _TRANSIENT_STATUS:
                    last_error = LLMError(f"HTTP {response.status_code}: {response.text[:200]!r}")
                    logger.warning(
                        "LLM transient error %d (attempt %d/%d): %s",
                        response.status_code,
                        attempt + 1,
                        self.max_retries + 1,
                        response.text[:100],
                    )
                else:
                    raise LLMError(f"LLM request failed: HTTP {response.status_code} {response.text[:200]!r}")
            if attempt < self.max_retries:
                delay = self.retry_backoff_base_seconds * (2**attempt)
                if delay:
                    await asyncio.sleep(delay)
        raise LLMError(f"LLM request failed after {self.max_retries + 1} attempts: {last_error!r}")

    def _content_and_usage(self, response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(f"LLM returned a non-JSON body: {exc}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Malformed chat-completions response: {exc}") from exc
        if not isinstance(content, str):
            raise LLMError("chat-completions content is not a string")
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        self._usage.record(
            prompt_tokens,
            completion_tokens,
            total_tokens,
            self._cost_inr(total_tokens),
        )
        return content

    def _cost_inr(self, total_tokens: int) -> float:
        rate_usd_per_million = self._settings.llm_cost_per_million_tokens_usd
        if rate_usd_per_million <= 0:
            return 0.0
        return total_tokens * (rate_usd_per_million / 1_000_000) * self._settings.usd_to_inr

    # -- usage accounting ----------------------------------------------------

    def get_usage(self) -> dict[str, Any]:
        """Return the cumulative usage summary (calls, tokens, estimated INR cost)."""
        return self._usage.summary()

    def reset_usage(self) -> None:
        """Zero all cumulative usage counters."""
        self._usage.reset()

    async def aclose(self) -> None:
        """Close the underlying HTTP client if we created it ourselves."""
        if self._owns_http:
            await self._http.aclose()


