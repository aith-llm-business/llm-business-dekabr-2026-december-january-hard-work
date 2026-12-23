"""Каталог моделей, тарифов OpenRouter и загрузчик ключа из локального .env."""

from __future__ import annotations

import os
from pathlib import Path

from pipeline.client import ModelSpec


TARIFF_DATE = "2026-12-23"
# Официальный курс ЦБ РФ на 2026-12-23 (https://www.cbr-xml-daily.ru/daily_json.js / cbr.ru)
USD_TO_RUB = 82.7624
USD_TO_RUB_DATE = "2026-12-23"
USD_TO_RUB_SOURCE = "https://www.cbr.ru/currency_base/daily/"

PIPELINE_SETTINGS = {
    "search_mode": "hybrid-rerank",
    "top_k": 3,
    "min_dense_score": 0.83,
    "temperature": 0.0,
    "max_tokens": 450,
    "response_format": "json_object",
    "timeout_s": 45.0,
    "max_attempts": 2,
    "retry_backoff_s": 1.0,
}

MODELS: dict[str, ModelSpec] = {
    "qwen3-14b": ModelSpec(
        key="qwen3-14b",
        display_name="Qwen3-14B (open-source, FP8)",
        openrouter_id="qwen/qwen3-14b",
        canonical_version="qwen/qwen3-14b-04-28 (HF Qwen/Qwen3-14B @ 40c069824f42)",
        provider_name="DeepInfra (deepinfra/fp8)",
        provider_order=("deepinfra/fp8",),
        quantization="fp8",
        is_open_source=True,
        input_usd_per_m=0.12,
        output_usd_per_m=0.24,
        cache_read_usd_per_m=0.0,
        cache_write_usd_per_m=0.0,
        disable_reasoning=True,
        tariff_url="https://openrouter.ai/qwen/qwen3-14b",
        tariff_date=TARIFF_DATE,
        weights_url="https://huggingface.co/Qwen/Qwen3-14B",
        license_name="Apache-2.0",
        license_url="https://huggingface.co/Qwen/Qwen3-14B/blob/main/LICENSE",
    ),
    "gemini-2.5-flash-lite": ModelSpec(
        key="gemini-2.5-flash-lite",
        display_name="Gemini 2.5 Flash-Lite",
        openrouter_id="google/gemini-2.5-flash-lite",
        canonical_version="google/gemini-2.5-flash-lite",
        provider_name="Google AI Studio",
        provider_order=("google-ai-studio",),
        quantization="unknown",
        is_open_source=False,
        input_usd_per_m=0.10,
        output_usd_per_m=0.40,
        cache_read_usd_per_m=0.01,
        cache_write_usd_per_m=0.0,
        disable_reasoning=True,
        tariff_url="https://openrouter.ai/google/gemini-2.5-flash-lite",
        tariff_date=TARIFF_DATE,
    ),
    "gpt-4.1-mini": ModelSpec(
        key="gpt-4.1-mini",
        display_name="GPT-4.1 mini",
        openrouter_id="openai/gpt-4.1-mini",
        canonical_version="openai/gpt-4.1-mini-2025-04-14",
        provider_name="OpenAI",
        provider_order=("openai",),
        quantization="unknown",
        is_open_source=False,
        input_usd_per_m=0.40,
        output_usd_per_m=1.60,
        cache_read_usd_per_m=0.10,
        cache_write_usd_per_m=0.0,
        disable_reasoning=False,
        tariff_url="https://openrouter.ai/openai/gpt-4.1-mini",
        tariff_date=TARIFF_DATE,
    ),
    "gpt-4.1": ModelSpec(
        key="gpt-4.1",
        display_name="GPT-4.1",
        openrouter_id="openai/gpt-4.1",
        canonical_version="openai/gpt-4.1-2025-04-14",
        provider_name="OpenAI",
        provider_order=("openai",),
        quantization="unknown",
        is_open_source=False,
        input_usd_per_m=2.00,
        output_usd_per_m=8.00,
        cache_read_usd_per_m=0.50,
        cache_write_usd_per_m=0.0,
        disable_reasoning=False,
        tariff_url="https://openrouter.ai/openai/gpt-4.1",
        tariff_date=TARIFF_DATE,
    ),
}

DEFAULT_MODEL_KEYS = ("qwen3-14b", "gemini-2.5-flash-lite", "gpt-4.1-mini", "gpt-4.1")


def load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Прочитать переменные из локального .env без сторонних зависимостей."""
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def get_openrouter_api_key(env_path: Path | None = None) -> str:
    """Получить OPENROUTER_API_KEY из окружения или локального .env."""
    from_env = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if from_env:
        return from_env
    from_file = load_dotenv(env_path).get("OPENROUTER_API_KEY", "").strip()
    if from_file:
        return from_file
    raise SystemExit(
        "Не найден OPENROUTER_API_KEY. Скопируйте .env.example в .env и добавьте ключ OpenRouter."
    )
