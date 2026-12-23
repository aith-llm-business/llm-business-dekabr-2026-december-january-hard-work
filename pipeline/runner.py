"""Исполнитель сквозного пайплайна SalonFlow: поиск контекста + LLM + повторы."""

from __future__ import annotations

import time
from dataclasses import dataclass

from context_search.search import DEFAULT_MODE, ContextResult, ContextSearch

from .client import CallRecord, ModelSpec, OpenRouterClient
from .prompts import build_messages
from .schema import PipelineOutput, parse_pipeline_output


TRANSIENT_STATUSES = {"timeout", "network_error", "http_error"}
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class PipelineRun:
    """Полный результат одного запуска пайплайна для одного запроса клиента."""

    model_key: str
    retrieval: ContextResult
    retrieval_s: float
    llm_s: float
    total_duration_s: float
    calls: list[CallRecord]
    output: PipelineOutput | None
    error: str | None

    @property
    def api_calls(self) -> int:
        return len(self.calls)

    @property
    def has_measured_tokens(self) -> bool:
        return bool(self.calls) and all(
            call.input_tokens is not None and call.output_tokens is not None for call in self.calls
        )

    @property
    def input_tokens(self) -> int | None:
        measured = [c.input_tokens for c in self.calls if c.input_tokens is not None]
        return sum(measured) if measured else None

    @property
    def cached_input_tokens(self) -> int | None:
        measured = [c.cached_input_tokens for c in self.calls if c.cached_input_tokens is not None]
        return sum(measured) if measured else None

    @property
    def cache_write_tokens(self) -> int | None:
        measured = [c.cache_write_tokens for c in self.calls if c.cache_write_tokens is not None]
        return sum(measured) if measured else None

    @property
    def uncached_input_tokens(self) -> int | None:
        measured = [c.uncached_input_tokens for c in self.calls if c.uncached_input_tokens is not None]
        return sum(measured) if measured else None

    @property
    def output_tokens(self) -> int | None:
        measured = [c.output_tokens for c in self.calls if c.output_tokens is not None]
        return sum(measured) if measured else None

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens

    @property
    def tariff_cost_usd(self) -> float | None:
        measured = [c.tariff_cost_usd for c in self.calls if c.tariff_cost_usd is not None]
        return sum(measured) if measured else None

    @property
    def reported_cost_usd(self) -> float | None:
        measured = [c.reported_cost_usd for c in self.calls if c.reported_cost_usd is not None]
        return sum(measured) if measured else None


class SalonFlowPipeline:
    """Сквозной пайплайн: локальная сборка контекста + генерация ответа по API."""

    def __init__(
        self,
        search: ContextSearch,
        client: OpenRouterClient,
        *,
        search_mode: str = DEFAULT_MODE,
        top_k: int = 3,
        max_attempts: int = 2,
        retry_backoff_s: float = 1.0,
    ):
        self.search = search
        self.client = client
        self.search_mode = search_mode
        self.top_k = top_k
        self.max_attempts = max_attempts
        self.retry_backoff_s = retry_backoff_s

    def run(self, query: str, spec: ModelSpec, *, service_id: str | None = None) -> PipelineRun:
        """Выполнить полный запуск пайплайна с замером wall-clock времени от старта до итога."""
        run_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        retrieval = self.search.get_salon_context(
            query,
            service_id=service_id,
            top_k=self.top_k,
            mode=self.search_mode,
        )
        retrieval_s = time.perf_counter() - retrieval_start

        messages = build_messages(query, retrieval)
        allowed_ids = {chunk.chunk_id for chunk in retrieval.chunks}

        calls: list[CallRecord] = []
        parsed: PipelineOutput | None = None
        last_error: str | None = None

        llm_start = time.perf_counter()
        for attempt in range(1, self.max_attempts + 1):
            attempt_messages = messages
            if attempt > 1 and last_error is not None and not last_error.startswith(("api_error", "timeout", "network_error", "http_")):
                attempt_messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            f"Предыдущий ответ не прошёл проверку схемы ({last_error}). "
                            "Верни строго валидный JSON-объект по заданной схеме без markdown и постороннего текста."
                        ),
                    },
                ]

            record = self.client.complete(spec, attempt_messages, attempt=attempt)
            calls.append(record)

            if record.status != "ok":
                last_error = record.error or record.status
                is_transient = (
                    record.status in TRANSIENT_STATUSES
                    or (record.http_status in TRANSIENT_HTTP_CODES)
                )
                if attempt < self.max_attempts and is_transient:
                    time.sleep(self.retry_backoff_s * attempt)
                    continue
                break

            parsed, parse_err = parse_pipeline_output(record.raw_content or "", allowed_ids)
            if parsed is not None:
                last_error = None
                break

            last_error = parse_err or "schema_error"
            if attempt < self.max_attempts:
                continue

        llm_s = time.perf_counter() - llm_start
        total_duration_s = time.perf_counter() - run_start
        return PipelineRun(
            model_key=spec.key,
            retrieval=retrieval,
            retrieval_s=retrieval_s,
            llm_s=llm_s,
            total_duration_s=total_duration_s,
            calls=calls,
            output=parsed,
            error=last_error,
        )
