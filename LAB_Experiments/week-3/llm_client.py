from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Protocol
from uuid import uuid4

import httpx2
import requests
from google import genai
from google.genai import types
from google.genai.errors import APIError
from requests.exceptions import ConnectionError, HTTPError, RequestException, Timeout


_RETRYABLE_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}
_logger = logging.getLogger(__name__)


class LLMProviderError(RuntimeError):
    """A provider error that states whether another attempt may help."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass(frozen=True)
class LLMResult:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    cost_note: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> LLMResult:
        """Generate a response and return provider usage metadata."""


class GeminiProvider:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GEMINI_API_KEY is missing from .env.")
        if not model.strip():
            raise ValueError("A Gemini model name is required.")
        if timeout_seconds <= 0:
            raise ValueError("Gemini timeout must be greater than zero.")

        self._api_key = api_key
        self.model = model.strip()
        timeout_ms = max(1, int(timeout_seconds * 1000))
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def generate(self, prompt: str) -> LLMResult:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except APIError as error:
            status = _status_code(getattr(error, "code", None))
            details = str(error).replace(self._api_key, "[REDACTED]")
            raise LLMProviderError(
                f"Gemini API request failed"
                f"{f' (HTTP {status})' if status is not None else ''}: {details}",
                retryable=status in _RETRYABLE_HTTP_STATUSES,
                status_code=status,
            ) from error
        except httpx2.TimeoutException as error:
            raise LLMProviderError(
                "Gemini request timed out.",
                retryable=True,
            ) from error
        except httpx2.TransportError as error:
            details = str(error).replace(self._api_key, "[REDACTED]")
            raise LLMProviderError(
                f"Gemini connection failed: {details}",
                retryable=True,
            ) from error

        usage = getattr(response, "usage_metadata", None)
        input_tokens = _token_count(getattr(usage, "prompt_token_count", 0))
        output_tokens = _token_count(getattr(usage, "candidates_token_count", 0))
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise LLMProviderError("Gemini returned an empty text response.")

        return LLMResult(
            text=text,
            provider="gemini",
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


class OllamaProvider:
    def __init__(
        self,
        model: str = "llama3.2",
        url: str = "http://localhost:11434/api/generate",
        connect_timeout_seconds: float = 5.0,
        response_timeout_seconds: float = 120.0,
    ) -> None:
        if connect_timeout_seconds <= 0 or response_timeout_seconds <= 0:
            raise ValueError("Ollama timeouts must be greater than zero.")
        self.model = model
        self.url = url
        self.timeout = (connect_timeout_seconds, response_timeout_seconds)

    def generate(self, prompt: str) -> LLMResult:
        try:
            response = requests.post(
                self.url,
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except Timeout as error:
            raise LLMProviderError(
                "Ollama request timed out.",
                retryable=True,
            ) from error
        except ConnectionError as error:
            raise LLMProviderError(
                "Cannot connect to Ollama at http://localhost:11434. "
                "Start Ollama and try again.",
                retryable=True,
            ) from error
        except HTTPError as error:
            status = (
                error.response.status_code
                if error.response is not None
                else None
            )
            raise LLMProviderError(
                f"Ollama returned HTTP {status or 'unknown'}.",
                retryable=status in _RETRYABLE_HTTP_STATUSES,
                status_code=status,
            ) from error
        except RequestException as error:
            raise LLMProviderError(f"Ollama request failed: {error}") from error

        if not isinstance(payload, dict):
            raise LLMProviderError("Ollama returned an invalid response document.")
        text = payload.get("response")
        if not isinstance(text, str) or not text.strip():
            raise LLMProviderError("Ollama returned no generated response text.")

        return LLMResult(
            text=text,
            provider="ollama",
            model=self.model,
            input_tokens=_token_count(payload.get("prompt_eval_count", 0)),
            output_tokens=_token_count(payload.get("eval_count", 0)),
            estimated_cost_usd=0.0,
            cost_note=(
                "Zero hosted API charge; local hardware and electricity costs "
                "are not included."
            ),
        )


class UsageLoggerProtocol(Protocol):
    def log_call(self, record: dict[str, object]) -> bool:
        """Persist a usage record and report whether it was saved."""


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider,
        usage_logger: UsageLoggerProtocol,
        *,
        gemini_input_price_per_million: float = 0.0,
        gemini_output_price_per_million: float = 0.0,
        max_attempts: int = 3,
        backoff_base_seconds: float = 0.5,
    ) -> None:
        if not 1 <= max_attempts <= 3:
            raise ValueError("max_attempts must be between 1 and 3.")
        if backoff_base_seconds < 0:
            raise ValueError("backoff_base_seconds cannot be negative.")
        self.provider = provider
        self.usage_logger = usage_logger
        self.gemini_input_price_per_million = _valid_price(
            gemini_input_price_per_million
        )
        self.gemini_output_price_per_million = _valid_price(
            gemini_output_price_per_million
        )
        self.max_attempts = max_attempts
        self.backoff_base_seconds = backoff_base_seconds

    def generate(self, prompt: str) -> LLMResult:
        request_id = str(uuid4())
        started = time.perf_counter()

        for attempt in range(self.max_attempts):
            try:
                provider_result = self.provider.generate(prompt)
            except LLMProviderError as error:
                if error.retryable and attempt + 1 < self.max_attempts:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
                    continue

                latency_ms = _elapsed_ms(started)
                self._log_record(
                    self._base_record(
                        request_id=request_id,
                        prompt=prompt,
                        provider=self._provider_name(),
                        model=self._model_name(),
                        status="failed",
                        latency_ms=latency_ms,
                        error=error,
                    )
                )
                raise

            latency_ms = _elapsed_ms(started)
            cost = self._estimate_cost(provider_result)
            result = replace(
                provider_result,
                latency_ms=latency_ms,
                estimated_cost_usd=cost,
                cost_note=self._cost_note(provider_result.provider),
            )
            record = self._base_record(
                request_id=request_id,
                prompt=prompt,
                provider=result.provider,
                model=result.model,
                status="success",
                latency_ms=result.latency_ms,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                estimated_cost_usd=result.estimated_cost_usd,
                cost_note=result.cost_note,
            )
            # Logging happens after generation; a logging failure never repeats
            # an already successful (and possibly billable) model request.
            self._log_record(record)
            return result

        raise RuntimeError("The LLM retry loop ended unexpectedly.")

    def _estimate_cost(self, result: LLMResult) -> float:
        if result.provider != "gemini":
            return 0.0
        return (
            result.input_tokens * self.gemini_input_price_per_million
            + result.output_tokens * self.gemini_output_price_per_million
        ) / 1_000_000

    def _cost_note(self, provider: str) -> str:
        if provider == "gemini":
            return (
                "Estimate uses configured per-million-token prices; verify "
                "these values against current provider pricing."
            )
        return (
            "Zero hosted API charge; local hardware and electricity costs "
            "are not included."
        )

    def _provider_name(self) -> str:
        return type(self.provider).__name__.replace("Provider", "").lower()

    def _model_name(self) -> str:
        return str(getattr(self.provider, "model", "unknown"))

    def _base_record(
        self,
        *,
        request_id: str,
        prompt: str,
        provider: str,
        model: str,
        status: str,
        latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        cost_note: str = "",
        error: LLMProviderError | None = None,
    ) -> dict[str, object]:
        record: dict[str, object] = {
            "request_id": request_id,
            "provider": provider,
            "model": model,
            "status": status,
            "prompt_characters": len(prompt),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "latency_ms": latency_ms,
            "estimated_cost_usd": estimated_cost_usd,
            "cost_note": cost_note,
        }
        if error is not None:
            record["error_type"] = type(error).__name__
            record["error_message"] = str(error)
            record["error_status_code"] = error.status_code
        return record

    def _log_record(self, record: dict[str, object]) -> None:
        if not self.usage_logger.log_call(record):
            _logger.error(
                "Usage record %s could not be saved; the LLM request was not repeated.",
                record["request_id"],
            )


def _token_count(value: object) -> int:
    try:
        count = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, count)


def _status_code(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _valid_price(value: float) -> float:
    price = float(value)
    if not math.isfinite(price) or price < 0:
        raise ValueError("Gemini token prices must be finite and non-negative.")
    return price


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
