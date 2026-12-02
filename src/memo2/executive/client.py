"""SQLite-cached Gemini API client with token accounting and retries."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class LLMCallResult(BaseModel):
    """Structured result of a single LLM text generation call."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cache_hit: bool


TransportFn = Callable[[str, str, str, float], tuple[str, int, int]]


def _build_cache_key(
    model: str, system_prompt: str, user_prompt: str, temperature: float
) -> str:
    """Compute a deterministic SHA-256 key for a generation request."""
    payload = json.dumps(
        {
            "model": model,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": round(temperature, 6),
        },
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _make_gemini_transport(api_key: str) -> TransportFn:
    """Build a google-genai transport function bound to api_key."""
    from google import genai
    from google.genai import types

    sdk_client = genai.Client(api_key=api_key)

    def _call(
        model: str, system_prompt: str, user_prompt: str, temperature: float
    ) -> tuple[str, int, int]:
        response = sdk_client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt or None,
                temperature=temperature,
            ),
        )
        text = response.text or ""
        usage = response.usage_metadata
        prompt_toks = int(getattr(usage, "prompt_token_count", 0) or 0)
        comp_toks = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, prompt_toks, comp_toks

    return _call


class CachedGeminiClient:
    """Deterministic SQLite-cached wrapper around the Gemini API.

    Caches responses by (model, system_prompt, user_prompt, temperature) so repeated
    evaluation runs and synthesis restarts incur zero duplicate API cost.
    """

    def __init__(
        self,
        cache_db_path: Path,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        transport: TransportFn | None = None,
    ) -> None:
        """Initialize the cached client.

        Args:
            cache_db_path: Path to the SQLite cache file (parent dirs auto-created).
            model: Default Gemini model identifier.
            api_key: Gemini API key (required if transport is not injected).
            max_retries: Maximum retry attempts on transient transport errors.
            backoff_seconds: Base exponential backoff delay in seconds.
            transport: Optional injectable callable for offline unit testing.
        """
        self.cache_db_path = cache_db_path
        self.model = model
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._api_key = api_key
        self._transport = transport
        self._init_db()

    def _init_db(self) -> None:
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _get_transport(self) -> TransportFn:
        if self._transport is None:
            if not self._api_key:
                raise ValueError(
                    "GEMINI_API_KEY is required when no custom transport is supplied."
                )
            self._transport = _make_gemini_transport(self._api_key)
        return self._transport

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        model: str | None = None,
    ) -> LLMCallResult:
        """Generate text with transparent SQLite caching and retry backoff.

        Args:
            user_prompt: User prompt text.
            system_prompt: Optional system instruction.
            temperature: Sampling temperature (default 0.0 for reproducibility).
            model: Optional per-call model override.

        Returns:
            LLMCallResult with text, token counts, latency, and cache hit flag.
        """
        active_model = model or self.model
        key = _build_cache_key(active_model, system_prompt, user_prompt, temperature)

        t_start = time.perf_counter()
        with sqlite3.connect(self.cache_db_path) as conn:
            row = conn.execute(
                "SELECT text, prompt_tokens, completion_tokens FROM llm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is not None:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return LLMCallResult(
                text=str(row[0]),
                model=active_model,
                prompt_tokens=int(row[1]),
                completion_tokens=int(row[2]),
                latency_ms=elapsed_ms,
                cache_hit=True,
            )

        transport = self._get_transport()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                text, prompt_toks, comp_toks = transport(
                    active_model, system_prompt, user_prompt, temperature
                )
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                with sqlite3.connect(self.cache_db_path) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO llm_cache
                        (cache_key, model, text, prompt_tokens, completion_tokens, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (key, active_model, text, prompt_toks, comp_toks, time.time()),
                    )
                    conn.commit()
                return LLMCallResult(
                    text=text,
                    model=active_model,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    latency_ms=elapsed_ms,
                    cache_hit=False,
                )
            except Exception as exc:  # noqa: BLE001 - retry transient SDK/network failures
                last_exc = exc
                delay = self.backoff_seconds * (2**attempt)
                logger.warning(
                    "LLM call failed (attempt %d/%d): %s. Retrying in %.2fs.",
                    attempt + 1,
                    self.max_retries,
                    exc,
                    delay,
                )
                if attempt + 1 < self.max_retries:
                    time.sleep(delay)

        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc
