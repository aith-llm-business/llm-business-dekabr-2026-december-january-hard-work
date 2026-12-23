"""Клиент OpenRouter API с точным учётом времени, токенов, кэша и стоимости."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass(frozen=True)
class ModelSpec:
    """Фиксированная спецификация модели и тарифа для замера."""

    key: str
    display_name: str
    openrouter_id: str
    canonical_version: str
    provider_name: str
    provider_order: tuple[str, ...]
    quantization: str
    is_open_source: bool
    input_usd_per_m: float
    output_usd_per_m: float
    cache_read_usd_per_m: float
    cache_write_usd_per_m: float
    disable_reasoning: bool
    tariff_url: str
    tariff_date: str
    weights_url: str | None = None
    license_name: str | None = None
    license_url: str | None = None


@dataclass(frozen=True)
class CallRecord:
    """Детализация одного HTTP-вызова LLM API внутри запуска пайплайна."""

    attempt: int
    status: str
    http_status: int | None
    duration_s: float
    generation_id: str | None
    routed_model: str | None
    routed_provider: str | None
    input_tokens: int | None
    cached_input_tokens: int | None
    cache_write_tokens: int | None
    uncached_input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    tariff_cost_usd: float | None
    reported_cost_usd: float | None
    error: str | None
    raw_content: str | None = None

    def to_log_dict(self, *, case_id: str, model_key: str) -> dict[str, Any]:
        """Словарь для обезличенного журнала вызовов (без текста клиента)."""
        return {
            "case_id": case_id,
            "model_key": model_key,
            "attempt": self.attempt,
            "status": self.status,
            "http_status": self.http_status,
            "duration_s": round(self.duration_s, 6),
            "generation_id": self.generation_id,
            "routed_model": self.routed_model,
            "routed_provider": self.routed_provider,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "tariff_cost_usd": round(self.tariff_cost_usd, 10) if self.tariff_cost_usd is not None else None,
            "reported_cost_usd": round(self.reported_cost_usd, 10) if self.reported_cost_usd is not None else None,
            "error": self.error,
        }


def compute_tariff_cost_usd(
    spec: ModelSpec,
    *,
    uncached_input_tokens: int,
    cached_input_tokens: int,
    cache_write_tokens: int,
    output_tokens: int,
) -> float:
    """Вычислить стоимость одного вызова по тарифу без двойного счёта кэша."""
    cache_read_rate = (
        spec.cache_read_usd_per_m if spec.cache_read_usd_per_m > 0 else spec.input_usd_per_m
    )
    cache_write_rate = (
        spec.cache_write_usd_per_m if spec.cache_write_usd_per_m > 0 else spec.input_usd_per_m
    )
    return (
        uncached_input_tokens * spec.input_usd_per_m
        + cached_input_tokens * cache_read_rate
        + cache_write_tokens * cache_write_rate
        + output_tokens * spec.output_usd_per_m
    ) / 1_000_000.0


class OpenRouterClient:
    """Синхронный HTTP-клиент OpenRouter Chat Completions."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout_s: float = 45.0,
        temperature: float = 0.0,
        max_tokens: int = 450,
    ):
        if not api_key or not api_key.strip():
            raise ValueError("Не задан OPENROUTER_API_KEY.")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._http = httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=15.0),
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/aith-llm-business/llm-business-dekabr-2026-december-january-hard-work",
                "X-Title": "SalonFlow Economics Benchmark",
            },
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "OpenRouterClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def complete(self, spec: ModelSpec, messages: list[dict[str, str]], *, attempt: int) -> CallRecord:
        """Выполнить один вызов модели и вернуть точную телеметрию."""
        body: dict[str, Any] = {
            "model": spec.openrouter_id,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "usage": {"include": True},
            "provider": {
                "order": list(spec.provider_order),
                "allow_fallbacks": False,
            },
        }
        if spec.quantization and spec.quantization != "unknown":
            body["provider"]["quantizations"] = [spec.quantization]
        if spec.disable_reasoning:
            body["reasoning"] = {"enabled": False}

        started = time.perf_counter()
        try:
            response = self._http.post(OPENROUTER_CHAT_URL, json=body)
            duration_s = time.perf_counter() - started
        except httpx.TimeoutException as exc:
            return CallRecord(
                attempt=attempt,
                status="timeout",
                http_status=None,
                duration_s=time.perf_counter() - started,
                generation_id=None,
                routed_model=None,
                routed_provider=None,
                input_tokens=None,
                cached_input_tokens=None,
                cache_write_tokens=None,
                uncached_input_tokens=None,
                output_tokens=None,
                reasoning_tokens=None,
                total_tokens=None,
                tariff_cost_usd=None,
                reported_cost_usd=None,
                error=f"timeout:{type(exc).__name__}",
            )
        except httpx.HTTPError as exc:
            return CallRecord(
                attempt=attempt,
                status="network_error",
                http_status=None,
                duration_s=time.perf_counter() - started,
                generation_id=None,
                routed_model=None,
                routed_provider=None,
                input_tokens=None,
                cached_input_tokens=None,
                cache_write_tokens=None,
                uncached_input_tokens=None,
                output_tokens=None,
                reasoning_tokens=None,
                total_tokens=None,
                tariff_cost_usd=None,
                reported_cost_usd=None,
                error=f"network_error:{type(exc).__name__}",
            )

        http_status = response.status_code
        try:
            payload = response.json()
        except ValueError:
            return CallRecord(
                attempt=attempt,
                status="http_error",
                http_status=http_status,
                duration_s=duration_s,
                generation_id=None,
                routed_model=None,
                routed_provider=None,
                input_tokens=None,
                cached_input_tokens=None,
                cache_write_tokens=None,
                uncached_input_tokens=None,
                output_tokens=None,
                reasoning_tokens=None,
                total_tokens=None,
                tariff_cost_usd=None,
                reported_cost_usd=None,
                error=f"http_{http_status}_non_json",
            )

        if http_status != 200 or "error" in payload:
            err_obj = payload.get("error", {})
            err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
            err_code = err_obj.get("code") if isinstance(err_obj, dict) else http_status
            return CallRecord(
                attempt=attempt,
                status="api_error",
                http_status=http_status,
                duration_s=duration_s,
                generation_id=payload.get("id"),
                routed_model=payload.get("model"),
                routed_provider=payload.get("provider"),
                input_tokens=None,
                cached_input_tokens=None,
                cache_write_tokens=None,
                uncached_input_tokens=None,
                output_tokens=None,
                reasoning_tokens=None,
                total_tokens=None,
                tariff_cost_usd=None,
                reported_cost_usd=None,
                error=f"api_error:{err_code}:{(err_msg or '')[:160]}",
            )

        usage = payload.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}

        cached_tokens = int(prompt_details.get("cached_tokens") or 0) if prompt_tokens is not None else None
        cache_write_tokens = int(prompt_details.get("cache_write_tokens") or 0) if prompt_tokens is not None else None
        reasoning_tokens = int(completion_details.get("reasoning_tokens") or 0) if completion_tokens is not None else None

        if prompt_tokens is not None and completion_tokens is not None:
            input_tokens = int(prompt_tokens)
            output_tokens = int(completion_tokens)
            cached = int(cached_tokens or 0)
            cwrite = int(cache_write_tokens or 0)
            uncached = max(0, input_tokens - cached - cwrite)
            total_tokens = input_tokens + output_tokens
            tariff_cost_usd = compute_tariff_cost_usd(
                spec,
                uncached_input_tokens=uncached,
                cached_input_tokens=cached,
                cache_write_tokens=cwrite,
                output_tokens=output_tokens,
            )
        else:
            input_tokens = None
            output_tokens = None
            uncached = None
            total_tokens = None
            tariff_cost_usd = None

        reported_cost = usage.get("cost")
        reported_cost_usd = float(reported_cost) if reported_cost is not None else None

        choices = payload.get("choices") or []
        content = None
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = msg.get("content")

        return CallRecord(
            attempt=attempt,
            status="ok",
            http_status=http_status,
            duration_s=duration_s,
            generation_id=payload.get("id"),
            routed_model=payload.get("model"),
            routed_provider=payload.get("provider"),
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            uncached_input_tokens=uncached,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            tariff_cost_usd=tariff_cost_usd,
            reported_cost_usd=reported_cost_usd,
            error=None,
            raw_content=content,
        )
