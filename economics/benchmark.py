"""Прогон единого пайплайна SalonFlow по всем моделям с сохранением обезличенного журнала."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from context_search.encoder import E5Encoder
from context_search.search import Chunk, ContextSearch
from evaluation.run import Case, load_cases
from pipeline.client import ModelSpec, OpenRouterClient
from pipeline.runner import SalonFlowPipeline
from pipeline.schema import evaluate_resolution

from .models import (
    DEFAULT_MODEL_KEYS,
    MODELS,
    PIPELINE_SETTINGS,
    USD_TO_RUB,
    get_openrouter_api_key,
)


ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_PATH = ROOT / "context_search" / "knowledge.json"
TEST_CASES_PATH = ROOT / "evaluation" / "test.jsonl"
DEFAULT_LOGS_DIR = Path(__file__).resolve().parent / "logs"

RUN_FIELDS = [
    "run_utc",
    "case_id",
    "category",
    "model_key",
    "openrouter_id",
    "provider",
    "expected_status",
    "retrieval_status",
    "retrieval_reason",
    "expected_ids",
    "retrieved_ids",
    "predicted_action",
    "requires_staff",
    "used_chunk_ids",
    "solved",
    "resolution_reason",
    "llm_consistent_with_retrieval",
    "llm_consistency_reason",
    "duration_s",
    "retrieval_s",
    "llm_s",
    "api_calls",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "total_tokens",
    "tariff_cost_usd",
    "reported_cost_usd",
    "tariff_cost_rub",
    "error",
]


def select_smoke_cases(cases: list[Case]) -> list[Case]:
    """Выбрать по одному характерному примеру каждого эталонного статуса."""
    chosen: list[Case] = []
    seen_statuses: set[str] = set()
    for case in cases:
        if case.expected_status not in seen_statuses:
            chosen.append(case)
            seen_statuses.add(case.expected_status)
        if len(seen_statuses) == 4:
            break
    return chosen


def load_existing_keys(runs_csv: Path) -> set[tuple[str, str]]:
    if not runs_csv.is_file():
        return set()
    done: set[tuple[str, str]] = set()
    with runs_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            done.add((row["model_key"], row["case_id"]))
    return done


def format_run_row(
    *,
    spec: ModelSpec,
    case: Case,
    run_utc: str,
    run: Any,
    check: Any,
) -> dict[str, Any]:
    tariff_usd = run.tariff_cost_usd
    tariff_rub = tariff_usd * USD_TO_RUB if tariff_usd is not None else None
    routed_providers = sorted({c.routed_provider for c in run.calls if c.routed_provider})
    provider_label = ",".join(routed_providers) if routed_providers else spec.provider_name

    return {
        "run_utc": run_utc,
        "case_id": case.id,
        "category": case.category,
        "model_key": spec.key,
        "openrouter_id": spec.openrouter_id,
        "provider": provider_label,
        "expected_status": case.expected_status,
        "retrieval_status": run.retrieval.status,
        "retrieval_reason": run.retrieval.reason or "",
        "expected_ids": " ".join(case.expected_ids),
        "retrieved_ids": " ".join(chunk.chunk_id for chunk in run.retrieval.chunks),
        "predicted_action": run.output.action if run.output else "",
        "requires_staff": str(run.output.requires_staff).lower() if run.output else "",
        "used_chunk_ids": " ".join(run.output.used_chunk_ids) if run.output else "",
        "solved": "true" if check.solved else "false",
        "resolution_reason": check.reason,
        "llm_consistent_with_retrieval": "true" if check.llm_consistent_with_retrieval else "false",
        "llm_consistency_reason": check.llm_consistency_reason,
        "duration_s": f"{run.total_duration_s:.6f}",
        "retrieval_s": f"{run.retrieval_s:.6f}",
        "llm_s": f"{run.llm_s:.6f}",
        "api_calls": run.api_calls,
        "input_tokens": "" if run.input_tokens is None else run.input_tokens,
        "cached_input_tokens": "" if run.cached_input_tokens is None else run.cached_input_tokens,
        "cache_write_tokens": "" if run.cache_write_tokens is None else run.cache_write_tokens,
        "uncached_input_tokens": "" if run.uncached_input_tokens is None else run.uncached_input_tokens,
        "output_tokens": "" if run.output_tokens is None else run.output_tokens,
        "total_tokens": "" if run.total_tokens is None else run.total_tokens,
        "tariff_cost_usd": "" if tariff_usd is None else f"{tariff_usd:.10f}",
        "reported_cost_usd": "" if run.reported_cost_usd is None else f"{run.reported_cost_usd:.10f}",
        "tariff_cost_rub": "" if tariff_rub is None else f"{tariff_rub:.8f}",
        "error": run.error or "",
    }


def run_model_sequence(
    *,
    spec: ModelSpec,
    cases: list[Case],
    chunks: list[Chunk],
    model_dir: Path,
    api_key: str,
    existing_keys: set[tuple[str, str]],
    runs_csv: Path,
    calls_jsonl: Path,
    write_lock: threading.Lock,
) -> dict[str, Any]:
    """Последовательно прогнать одну модель по всем кейсам (без самоиндуцированного rate-limit)."""
    qdrant = QdrantClient(":memory:")
    solved_count = 0
    error_count = 0
    processed = 0
    skipped = 0
    total_usd = 0.0

    try:
        encoder = E5Encoder(model_dir)
        search = ContextSearch(qdrant, encoder, chunks)
        with OpenRouterClient(
            api_key,
            timeout_s=PIPELINE_SETTINGS["timeout_s"],
            temperature=PIPELINE_SETTINGS["temperature"],
            max_tokens=PIPELINE_SETTINGS["max_tokens"],
        ) as llm:
            pipe = SalonFlowPipeline(
                search,
                llm,
                search_mode=PIPELINE_SETTINGS["search_mode"],
                top_k=PIPELINE_SETTINGS["top_k"],
                max_attempts=PIPELINE_SETTINGS["max_attempts"],
                retry_backoff_s=PIPELINE_SETTINGS["retry_backoff_s"],
            )
            for idx, case in enumerate(cases, start=1):
                if (spec.key, case.id) in existing_keys:
                    skipped += 1
                    continue

                run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                run = pipe.run(case.query, spec)
                retrieved_ids = [chunk.chunk_id for chunk in run.retrieval.chunks]
                check = evaluate_resolution(
                    output=run.output,
                    parse_or_api_error=run.error,
                    retrieval_status=run.retrieval.status,
                    retrieved_chunk_ids=retrieved_ids,
                    expected_status=case.expected_status,
                    expected_ids=case.expected_ids,
                )

                row = format_run_row(spec=spec, case=case, run_utc=run_utc, run=run, check=check)
                call_dicts = [
                    {"run_utc": run_utc, **call.to_log_dict(case_id=case.id, model_key=spec.key)}
                    for call in run.calls
                ]

                with write_lock:
                    file_exists = runs_csv.is_file() and runs_csv.stat().st_size > 0
                    with runs_csv.open("a", encoding="utf-8-sig", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=RUN_FIELDS, lineterminator="\n")
                        if not file_exists:
                            writer.writeheader()
                        writer.writerow(row)
                    with calls_jsonl.open("a", encoding="utf-8") as handle:
                        for call_dict in call_dicts:
                            handle.write(json.dumps(call_dict, ensure_ascii=False) + "\n")

                processed += 1
                if check.solved:
                    solved_count += 1
                if run.error:
                    error_count += 1
                if run.tariff_cost_usd is not None:
                    total_usd += run.tariff_cost_usd

                if processed % 25 == 0 or idx == len(cases):
                    print(
                        f"[{spec.key}] {idx}/{len(cases)} | новых={processed} пропуск={skipped} "
                        f"решено={solved_count} ошибок={error_count} расход=${total_usd:.4f}",
                        flush=True,
                    )
    finally:
        qdrant.close()

    return {
        "model_key": spec.key,
        "processed": processed,
        "skipped": skipped,
        "solved_new": solved_count,
        "errors_new": error_count,
        "cost_usd_new": round(total_usd, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Локальная папка Xenova/multilingual-e5-small для живого замера поиска",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(DEFAULT_MODEL_KEYS),
        help="Список моделей для прогона",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_LOGS_DIR,
        help="Каталог для сохранения runs.csv и calls.jsonl",
    )
    parser.add_argument("--smoke", action="store_true", help="Пробный прогон на 4 примерах (по одному на статус)")
    parser.add_argument("--limit", type=int, help="Ограничить число первых запросов из test.jsonl")
    parser.add_argument("--resume", action="store_true", help="Пропускать уже записанные пары (model_key, case_id)")
    parser.add_argument(
        "--parallel-models",
        action="store_true",
        help="Запускать разные модели в отдельных потоках (каждая модель идёт строго последовательно)",
    )
    args = parser.parse_args()

    api_key = get_openrouter_api_key()
    records = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    chunks = [Chunk(source="context_search/knowledge.json", **record) for record in records]
    all_cases = load_cases(TEST_CASES_PATH, {chunk.chunk_id for chunk in chunks})

    if args.smoke:
        cases = select_smoke_cases(all_cases)
    elif args.limit is not None:
        cases = all_cases[: args.limit]
    else:
        cases = all_cases

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = args.output_dir / "runs.csv"
    calls_jsonl = args.output_dir / "calls.jsonl"
    meta_json = args.output_dir / "benchmark_meta.json"

    if not args.resume:
        for path in (runs_csv, calls_jsonl):
            if path.exists():
                path.unlink()
        existing_keys: set[tuple[str, str]] = set()
    else:
        existing_keys = load_existing_keys(runs_csv)

    specs = [MODELS[key] for key in args.models]
    write_lock = threading.Lock()
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    summaries: list[dict[str, Any]] = []
    if args.parallel_models and len(specs) > 1:
        with ThreadPoolExecutor(max_workers=len(specs)) as pool:
            futures = {
                pool.submit(
                    run_model_sequence,
                    spec=spec,
                    cases=cases,
                    chunks=chunks,
                    model_dir=args.model_dir,
                    api_key=api_key,
                    existing_keys=existing_keys,
                    runs_csv=runs_csv,
                    calls_jsonl=calls_jsonl,
                    write_lock=write_lock,
                ): spec.key
                for spec in specs
            }
            for future in as_completed(futures):
                summaries.append(future.result())
    else:
        for spec in specs:
            summaries.append(
                run_model_sequence(
                    spec=spec,
                    cases=cases,
                    chunks=chunks,
                    model_dir=args.model_dir,
                    api_key=api_key,
                    existing_keys=existing_keys,
                    runs_csv=runs_csv,
                    calls_jsonl=calls_jsonl,
                    write_lock=write_lock,
                )
            )

    finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = {
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "cases_count": len(cases),
        "smoke": args.smoke,
        "models": [spec.key for spec in specs],
        "pipeline_settings": PIPELINE_SETTINGS,
        "usd_to_rub": USD_TO_RUB,
        "environment": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "run_summaries": summaries,
    }
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
