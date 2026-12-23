"""Воспроизводимый расчёт квантилей, экономики API, TCO собственного сервера и графика по журналу."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .assumptions import API_FIXED_COSTS, QWEN3_14B_ARCH, SALON_WORKLOAD, SERVER_CONFIG
from .models import DEFAULT_MODEL_KEYS, MODELS, PIPELINE_SETTINGS, USD_TO_RUB, USD_TO_RUB_DATE, USD_TO_RUB_SOURCE


HERE = Path(__file__).resolve().parent
DEFAULT_LOGS_DIR = HERE / "logs"
SUMMARY_PATH = HERE / "summary.json"
CHART_PATH = HERE / "cost_comparison.png"

QUANTILE_METHOD = "linear"  # Hyndman & Fan Type 7 (numpy.percentile default)


def _to_float(val: str) -> float | None:
    val = (val or "").strip()
    return float(val) if val else None


def _to_int(val: str) -> int | None:
    val = (val or "").strip()
    return int(val) if val else None


def binomial_quantile_ci(values: list[float], q: float = 0.95, alpha: float = 0.05) -> dict[str, Any]:
    """Точный непараметрический доверительный интервал (1 - alpha) для квантиля q по порядковым статистикам."""
    n = len(values)
    if n == 0:
        return {"n": 0, "tail_above_q": 0, "ci_low": None, "ci_high": None, "coverage": None}

    ordered = sorted(values)
    probs = [math.comb(n, k) * (q**k) * ((1.0 - q) ** (n - k)) for k in range(n + 1)]

    # Находим наибольший индекс low (0-based в ordered -> k=low+1), при котором P(X <= low) <= alpha/2
    cum = 0.0
    low_idx = 0
    for k in range(n + 1):
        cum += probs[k]
        if cum <= alpha / 2:
            low_idx = k
        else:
            break

    # Находим наименьший индекс high (1-based порядковая статистика), при котором P(X >= high) <= alpha/2
    cum_tail = 0.0
    high_idx = n - 1
    for k in range(n, -1, -1):
        cum_tail += probs[k]
        if cum_tail <= alpha / 2:
            high_idx = k - 1
        else:
            break

    low_idx = max(0, min(n - 1, low_idx))
    high_idx = max(low_idx, min(n - 1, high_idx))
    # Точное покрытие P(low_idx + 1 <= X <= high_idx)
    coverage = sum(probs[low_idx + 1 : high_idx + 1])

    p_est = float(np.percentile(ordered, q * 100, method=QUANTILE_METHOD))
    tail_above = sum(1 for v in ordered if v > p_est)
    return {
        "n": n,
        "tail_above_p95": tail_above,
        "order_stat_low_1based": low_idx + 1,
        "order_stat_high_1based": high_idx + 1,
        "ci_low": round(ordered[low_idx], 4),
        "ci_high": round(ordered[high_idx], 4),
        "exact_coverage": round(coverage, 4),
    }


def compute_quantiles(values: list[float], *, decimals: int = 3) -> dict[str, Any]:
    if not values:
        return {"n": 0, "p50": None, "p90": None, "p95": None, "mean": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50": round(float(np.percentile(arr, 50, method=QUANTILE_METHOD)), decimals),
        "p90": round(float(np.percentile(arr, 90, method=QUANTILE_METHOD)), decimals),
        "p95": round(float(np.percentile(arr, 95, method=QUANTILE_METHOD)), decimals),
        "mean": round(float(arr.mean()), decimals),
        "min": round(float(arr.min()), decimals),
        "max": round(float(arr.max()), decimals),
        "p95_ci95": binomial_quantile_ci(values, q=0.95, alpha=0.05),
    }


def load_logs(logs_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    runs_path = logs_dir / "runs.csv"
    calls_path = logs_dir / "calls.jsonl"
    with runs_path.open("r", encoding="utf-8-sig", newline="") as handle:
        runs = list(csv.DictReader(handle))
    calls = [
        json.loads(line)
        for line in calls_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return runs, calls


def build_worked_example(runs: list[dict[str, str]], calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Выбрать наглядный пример из журнала (предпочтительно с повтором или мульти-чанковым ответом) и расписать расчёт."""
    calls_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for call in calls:
        calls_by_key.setdefault((call["model_key"], call["case_id"]), []).append(call)

    # Сначала ищем показательный запуск: с оплаченным повтором И кэшированными токенами (без двойного счёта кэша)
    chosen_run: dict[str, str] | None = None
    for row in runs:
        if int(row["api_calls"]) > 1 and int(row["cached_input_tokens"] or 0) > 0 and row["tariff_cost_usd"]:
            chosen_run = row
            break
    if chosen_run is None:
        for row in runs:
            if int(row["api_calls"]) > 1 and row["tariff_cost_usd"]:
                chosen_run = row
                break
    if chosen_run is None:
        chosen_run = next(row for row in runs if row["tariff_cost_usd"])

    spec = MODELS[chosen_run["model_key"]]
    run_calls = sorted(calls_by_key[(chosen_run["model_key"], chosen_run["case_id"])], key=lambda c: c["attempt"])

    step_calls = []
    total_in = 0
    total_cached = 0
    total_uncached = 0
    total_out = 0
    total_usd = 0.0
    for c in run_calls:
        inp = int(c["input_tokens"] or 0)
        cached = int(c["cached_input_tokens"] or 0)
        cwrite = int(c["cache_write_tokens"] or 0)
        uncached = int(c["uncached_input_tokens"] or 0)
        out = int(c["output_tokens"] or 0)
        cache_rate = spec.cache_read_usd_per_m if spec.cache_read_usd_per_m > 0 else spec.input_usd_per_m
        cost_usd = (uncached * spec.input_usd_per_m + cached * cache_rate + out * spec.output_usd_per_m) / 1_000_000.0
        total_in += inp
        total_cached += cached
        total_uncached += uncached
        total_out += out
        total_usd += cost_usd
        step_calls.append(
            {
                "attempt": c["attempt"],
                "status": c["status"],
                "generation_id": c["generation_id"],
                "duration_s": c["duration_s"],
                "input_tokens": inp,
                "cached_input_tokens": cached,
                "uncached_input_tokens": uncached,
                "output_tokens": out,
                "cost_usd": round(cost_usd, 10),
                "reported_cost_usd": c["reported_cost_usd"],
            }
        )

    return {
        "case_id": chosen_run["case_id"],
        "category": chosen_run["category"],
        "model_key": spec.key,
        "openrouter_id": spec.openrouter_id,
        "provider": chosen_run["provider"],
        "solved": chosen_run["solved"] == "true",
        "retrieval_s": round(float(chosen_run["retrieval_s"]), 6),
        "llm_s": round(float(chosen_run["llm_s"]), 6),
        "total_duration_s": round(float(chosen_run["duration_s"]), 6),
        "api_calls": len(step_calls),
        "calls": step_calls,
        "tariffs_usd_per_m": {
            "input": spec.input_usd_per_m,
            "cache_read": spec.cache_read_usd_per_m,
            "output": spec.output_usd_per_m,
        },
        "sum_input_tokens": total_in,
        "sum_cached_input_tokens": total_cached,
        "sum_uncached_input_tokens": total_uncached,
        "sum_output_tokens": total_out,
        "sum_total_tokens": total_in + total_out,
        "total_cost_usd": round(total_usd, 10),
        "usd_to_rub": USD_TO_RUB,
        "total_cost_rub": round(total_usd * USD_TO_RUB, 6),
    }


def analyze_models(runs: list[dict[str, str]], calls: list[dict[str, Any]]) -> dict[str, Any]:
    expected_tasks = SALON_WORKLOAD["expected_solved_tasks_per_month"]
    api_fixed_rub = API_FIXED_COSTS["total_fixed_rub"]

    results: dict[str, Any] = {}
    for model_key in DEFAULT_MODEL_KEYS:
        spec = MODELS[model_key]
        m_runs = [r for r in runs if r["model_key"] == model_key]
        m_calls = [c for c in calls if c["model_key"] == model_key]
        if not m_runs:
            continue

        durations = [_to_float(r["duration_s"]) for r in m_runs]
        durations_measured = [v for v in durations if v is not None]

        retrieval_times = [float(r["retrieval_s"]) for r in m_runs if _to_float(r["retrieval_s"]) is not None]

        in_tokens = [v for v in (_to_int(r["input_tokens"]) for r in m_runs) if v is not None]
        out_tokens = [v for v in (_to_int(r["output_tokens"]) for r in m_runs) if v is not None]
        # Сначала складываем вход и выход каждого запуска, затем вычисляем квантили!
        tot_tokens: list[float] = []
        for r in m_runs:
            i_tok = _to_int(r["input_tokens"])
            o_tok = _to_int(r["output_tokens"])
            if i_tok is not None and o_tok is not None:
                tot_tokens.append(float(i_tok + o_tok))

        cached_tokens_total = sum(_to_int(r["cached_input_tokens"]) or 0 for r in m_runs)
        reasoning_tokens_total = sum(int(c.get("reasoning_tokens") or 0) for c in m_calls)

        solved_runs = sum(1 for r in m_runs if r["solved"] == "true")
        llm_consistent_runs = sum(1 for r in m_runs if r["llm_consistent_with_retrieval"] == "true")
        error_runs = sum(1 for r in m_runs if (r["error"] or "").strip() != "")
        missing_token_runs = sum(
            1 for r in m_runs if _to_int(r["input_tokens"]) is None or _to_int(r["output_tokens"]) is None
        )
        retry_runs = sum(1 for r in m_runs if int(r["api_calls"]) > 1)
        total_api_calls = sum(int(r["api_calls"]) for r in m_runs)

        tariff_costs_usd = [v for v in (_to_float(r["tariff_cost_usd"]) for r in m_runs) if v is not None]
        reported_costs_usd = [v for v in (_to_float(r["reported_cost_usd"]) for r in m_runs) if v is not None]
        total_tariff_usd = sum(tariff_costs_usd)
        total_reported_usd = sum(reported_costs_usd)
        total_cost_rub = total_tariff_usd * USD_TO_RUB

        if solved_runs > 0:
            var_cost_per_solved_usd = total_tariff_usd / solved_runs
            var_cost_per_solved_rub = total_cost_rub / solved_runs
            monthly_var_rub = expected_tasks * var_cost_per_solved_rub
            monthly_total_rub = monthly_var_rub + api_fixed_rub
            full_cost_per_solved_rub = monthly_total_rub / expected_tasks
        else:
            var_cost_per_solved_usd = None
            var_cost_per_solved_rub = None
            monthly_var_rub = None
            monthly_total_rub = None
            full_cost_per_solved_rub = None

        reasons = Counter(r["resolution_reason"] for r in m_runs)
        routed_providers = Counter(c.get("routed_provider") or "unknown" for c in m_calls)
        routed_models = Counter(c.get("routed_model") or "unknown" for c in m_calls)

        # Максимальное расхождение между расчётом по тарифу и reported_cost_usd OpenRouter
        rel_diffs = []
        for c in m_calls:
            tc = c.get("tariff_cost_usd")
            rc = c.get("reported_cost_usd")
            if tc and rc:
                rel_diffs.append(abs(tc - rc) / max(tc, 1e-12))

        results[model_key] = {
            "display_name": spec.display_name,
            "openrouter_id": spec.openrouter_id,
            "canonical_version": spec.canonical_version,
            "provider_name": spec.provider_name,
            "quantization": spec.quantization,
            "is_open_source": spec.is_open_source,
            "tariffs_usd_per_m": {
                "input": spec.input_usd_per_m,
                "output": spec.output_usd_per_m,
                "cache_read": spec.cache_read_usd_per_m,
                "cache_write": spec.cache_write_usd_per_m,
                "date": spec.tariff_date,
                "url": spec.tariff_url,
            },
            "weights_url": spec.weights_url,
            "license_name": spec.license_name,
            "license_url": spec.license_url,
            "runs": len(m_runs),
            "solved": solved_runs,
            "solve_rate": round(solved_runs / len(m_runs), 4),
            "llm_consistent": llm_consistent_runs,
            "llm_consistency_rate": round(llm_consistent_runs / len(m_runs), 4),
            "error_runs": error_runs,
            "missing_token_runs": missing_token_runs,
            "retry_runs": retry_runs,
            "total_api_calls": total_api_calls,
            "mean_calls_per_run": round(total_api_calls / len(m_runs), 4),
            "routed_providers": dict(routed_providers),
            "routed_models": dict(routed_models),
            "resolution_reasons": dict(sorted(reasons.items())),
            "quantiles": {
                "duration_s": compute_quantiles(durations_measured, decimals=3),
                "retrieval_s": compute_quantiles(retrieval_times, decimals=4),
                "input_tokens": compute_quantiles([float(x) for x in in_tokens], decimals=1),
                "output_tokens": compute_quantiles([float(x) for x in out_tokens], decimals=1),
                "total_tokens": compute_quantiles(tot_tokens, decimals=1),
            },
            "tokens_totals": {
                "input_tokens": int(sum(in_tokens)),
                "cached_input_tokens": int(cached_tokens_total),
                "output_tokens": int(sum(out_tokens)),
                "reasoning_tokens": int(reasoning_tokens_total),
                "total_tokens": int(sum(in_tokens) + sum(out_tokens)),
                "output_tokens_per_solved_task": round(sum(out_tokens) / solved_runs, 2) if solved_runs else None,
            },
            "costs": {
                "total_tariff_usd": round(total_tariff_usd, 6),
                "total_reported_usd": round(total_reported_usd, 6),
                "max_call_cost_rel_diff": round(max(rel_diffs), 6) if rel_diffs else 0.0,
                "total_cost_rub": round(total_cost_rub, 4),
                "variable_cost_per_solved_usd": round(var_cost_per_solved_usd, 8) if var_cost_per_solved_usd is not None else None,
                "variable_cost_per_solved_rub": round(var_cost_per_solved_rub, 6) if var_cost_per_solved_rub is not None else None,
                "monthly_variable_rub_at_expected": round(monthly_var_rub, 2) if monthly_var_rub is not None else None,
                "monthly_fixed_rub": round(api_fixed_rub, 2),
                "monthly_total_rub_at_expected": round(monthly_total_rub, 2) if monthly_total_rub is not None else None,
                "full_cost_per_solved_rub_at_expected": round(full_cost_per_solved_rub, 4) if full_cost_per_solved_rub is not None else None,
            },
        }
    return results


def compute_server_economics(oss_stats: dict[str, Any]) -> dict[str, Any]:
    """Рассчитать VRAM, производительность, предельную мощность и TCO собственного сервера для Qwen3-14B-FP8."""
    cfg = SERVER_CONFIG
    arch = QWEN3_14B_ARCH
    workload = SALON_WORKLOAD

    # 1. Расчёт VRAM и KV-кэша под фактические длины входа и выхода из журнала
    p95_total_tokens = float(oss_stats["quantiles"]["total_tokens"]["p95"])
    design_seq_len = max(2048, int(math.ceil(p95_total_tokens / 512.0) * 512))  # с запасом на 2048 токенов
    usable_vram_gib = cfg["gpu_vram_gib"] * cfg["gpu_memory_utilization"]
    kv_pool_gib = usable_vram_gib - arch["fp8_weights_gib"] - cfg["vllm_runtime_overhead_gib"]
    kv_per_req_bf16_gib = (design_seq_len * arch["kv_bytes_per_token_bf16"]) / (1024**3)
    kv_per_req_actual_p95_gib = (p95_total_tokens * arch["kv_bytes_per_token_bf16"]) / (1024**3)
    max_concurrent_at_design = int(kv_pool_gib // kv_per_req_bf16_gib)
    max_concurrent_at_p95 = int(kv_pool_gib // kv_per_req_actual_p95_gib)

    # 2. CAPEX и постоянные/переменные OPEX (₽/мес)
    capex_total_rub = sum(item["total_rub"] for item in cfg["bom_rub"])
    monthly_capex_rub = capex_total_rub / cfg["useful_life_months"]

    colo_fixed_rub = cfg["colocation_rack_and_net_fixed_rub_per_month"]
    elec_rate = cfg["electricity_rub_per_kwh_incl_vat"]
    pue = cfg["datacenter_pue"]
    idle_elec_kwh_mo = (cfg["idle_power_w"] / 1000.0) * pue * cfg["hours_per_month"]
    idle_elec_fixed_rub = idle_elec_kwh_mo * elec_rate

    admin_first_rub = cfg["admin_first_server_rub_per_month"]
    admin_extra_rub = cfg["admin_additional_server_rub_per_month"]
    external_shared_rub = cfg["external_shared_services_rub_per_month"]

    first_server_fixed_rub = (
        monthly_capex_rub + colo_fixed_rub + idle_elec_fixed_rub + admin_first_rub + external_shared_rub
    )
    additional_server_fixed_rub = (
        monthly_capex_rub + colo_fixed_rub + idle_elec_fixed_rub + admin_extra_rub
    )

    # 3. Предельная мощность одного сервера с учётом вызовов, неудачных попыток, часов работы и пиков
    output_tokens_per_solved = float(oss_stats["tokens_totals"]["output_tokens_per_solved_task"])
    sustained_tok_s = cfg["sustained_sla_output_tok_s"]
    active_seconds_per_month = (
        workload["working_hours_per_day"] * 3600 * workload["working_days_per_month"]
    )
    peak_factor = workload["peak_to_average_ratio"]

    # Средняя допустимая скорость генерации в рабочие часы с учётом пикового коэффициента
    effective_avg_tok_s = sustained_tok_s / peak_factor
    capacity_solved_per_server = int(math.floor((active_seconds_per_month * effective_avg_tok_s) / output_tokens_per_solved))

    # Чувствительность: 24/7 равномерная SaaS-нагрузка (20 ч/день, пик 1.5x, оптимистичный throughput 656 tok/s)
    saas_active_s = 20 * 3600 * 30
    saas_capacity_per_server = int(
        math.floor((saas_active_s * (cfg["optimistic_output_tok_s"] / 1.5)) / output_tokens_per_solved)
    )

    # 4. Переменные затраты на электричество под нагрузкой (₽ на 1 решённую задачу)
    # Активные GPU-секунды на 1 решённую задачу = output_tokens_per_solved / sustained_tok_s
    active_gpu_seconds_per_solved = output_tokens_per_solved / sustained_tok_s
    variable_elec_kwh_per_solved = (
        (cfg["incremental_active_gpu_power_w"] / 1000.0) * pue * (active_gpu_seconds_per_solved / 3600.0)
    )
    variable_elec_rub_per_solved = variable_elec_kwh_per_solved * elec_rate

    # Расчёт на ожидаемой нагрузке салона (3 600 решённых задач/мес)
    expected_tasks = workload["expected_solved_tasks_per_month"]
    monthly_total_at_expected = first_server_fixed_rub + expected_tasks * variable_elec_rub_per_solved
    full_cost_per_solved_at_expected = monthly_total_at_expected / expected_tasks

    # Предельная (минимально достижимая) себестоимость 1 задачи на полной мощности 1 сервера и на N серверах
    cost_at_full_1_server = first_server_fixed_rub + capacity_solved_per_server * variable_elec_rub_per_solved
    min_unit_cost_1_server = cost_at_full_1_server / capacity_solved_per_server
    marginal_unit_cost_extra_server = (
        additional_server_fixed_rub / capacity_solved_per_server + variable_elec_rub_per_solved
    )
    saas_min_unit_cost = (
        additional_server_fixed_rub / saas_capacity_per_server + variable_elec_rub_per_solved
    )

    return {
        "config_name": cfg["name"],
        "gpu": cfg["gpu_name"],
        "vram": {
            "total_vram_gib": cfg["gpu_vram_gib"],
            "usable_vram_gib": round(usable_vram_gib, 2),
            "fp8_weights_gib": arch["fp8_weights_gib"],
            "runtime_overhead_gib": cfg["vllm_runtime_overhead_gib"],
            "kv_cache_pool_gib": round(kv_pool_gib, 2),
            "p95_total_tokens_observed": round(p95_total_tokens, 1),
            "design_seq_len_tokens": design_seq_len,
            "kv_per_request_design_mib": round(kv_per_req_bf16_gib * 1024, 1),
            "kv_per_request_p95_mib": round(kv_per_req_actual_p95_gib * 1024, 1),
            "max_concurrent_requests_at_design": max_concurrent_at_design,
            "max_concurrent_requests_at_p95": max_concurrent_at_p95,
        },
        "performance": {
            "benchmark_ref_model": cfg["benchmark_ref_model"],
            "benchmark_ref_server_output_tok_s": cfg["benchmark_ref_server_output_tok_s"],
            "benchmark_ref_offline_output_tok_s": cfg["benchmark_ref_offline_output_tok_s"],
            "benchmark_ref_url": cfg["benchmark_ref_url"],
            "single_stream_roofline_tok_s": round(cfg["gpu_bandwidth_gb_s"] / arch["fp8_weights_gb"], 1),
            "sustained_sla_output_tok_s": sustained_tok_s,
            "output_tokens_per_solved_task": round(output_tokens_per_solved, 2),
            "mean_calls_per_run": oss_stats["mean_calls_per_run"],
            "solve_rate": oss_stats["solve_rate"],
            "working_hours_per_day": workload["working_hours_per_day"],
            "working_days_per_month": workload["working_days_per_month"],
            "active_seconds_per_month": active_seconds_per_month,
            "peak_to_average_ratio": peak_factor,
            "capacity_solved_tasks_per_month_1_server": capacity_solved_per_server,
            "saas_20h_1p5x_capacity_per_server": saas_capacity_per_server,
        },
        "costs_rub": {
            "capex_total_rub": round(capex_total_rub, 2),
            "useful_life_months": cfg["useful_life_months"],
            "monthly_capex_amortization_rub": round(monthly_capex_rub, 2),
            "monthly_colocation_fixed_rub": round(colo_fixed_rub, 2),
            "monthly_idle_electricity_fixed_rub": round(idle_elec_fixed_rub, 2),
            "idle_electricity_kwh_per_month": round(idle_elec_kwh_mo, 1),
            "monthly_admin_first_server_rub": round(admin_first_rub, 2),
            "monthly_admin_additional_server_rub": round(admin_extra_rub, 2),
            "monthly_external_shared_services_rub": round(external_shared_rub, 2),
            "first_server_total_fixed_rub": round(first_server_fixed_rub, 2),
            "additional_server_fixed_rub": round(additional_server_fixed_rub, 2),
            "variable_electricity_rub_per_solved_task": round(variable_elec_rub_per_solved, 8),
            "monthly_total_rub_at_expected": round(monthly_total_at_expected, 2),
            "full_cost_per_solved_rub_at_expected": round(full_cost_per_solved_at_expected, 4),
            "monthly_total_rub_at_1_server_capacity": round(cost_at_full_1_server, 2),
            "min_unit_cost_rub_at_1_server_capacity": round(min_unit_cost_1_server, 5),
            "marginal_unit_cost_rub_additional_server": round(marginal_unit_cost_extra_server, 5),
            "saas_high_util_unit_cost_rub": round(saas_min_unit_cost, 5),
        },
    }


def server_monthly_cost(tasks: float, srv: dict[str, Any]) -> float:
    """Ступенчатая функция полных месячных расходов собственного сервера (с покупкой доп. серверов сверх мощности)."""
    cap = srv["performance"]["capacity_solved_tasks_per_month_1_server"]
    fixed_1 = srv["costs_rub"]["first_server_total_fixed_rub"]
    fixed_extra = srv["costs_rub"]["additional_server_fixed_rub"]
    var_per_task = srv["costs_rub"]["variable_electricity_rub_per_solved_task"]
    n_servers = max(1, int(math.ceil(tasks / cap))) if tasks > 0 else 1
    return fixed_1 + (n_servers - 1) * fixed_extra + tasks * var_per_task


def compute_breakevens(model_stats: dict[str, Any], srv: dict[str, Any]) -> dict[str, Any]:
    """Найти точки пересечения линий API и собственного сервера (в пределах 1 сервера и при ступенчатом масштабировании)."""
    cap = srv["performance"]["capacity_solved_tasks_per_month_1_server"]
    srv_fixed_1 = srv["costs_rub"]["first_server_total_fixed_rub"]
    srv_var = srv["costs_rub"]["variable_electricity_rub_per_solved_task"]
    api_fixed = API_FIXED_COSTS["total_fixed_rub"]

    cheapest_key = min(
        (k for k, v in model_stats.items() if v["costs"]["variable_cost_per_solved_rub"] is not None),
        key=lambda k: model_stats[k]["costs"]["variable_cost_per_solved_rub"],
    )

    intersections: dict[str, Any] = {}
    for key, stats in model_stats.items():
        api_var = stats["costs"]["variable_cost_per_solved_rub"]
        if api_var is None:
            intersections[key] = {"status": "no_solved_tasks"}
            continue
        slope_diff = api_var - srv_var
        if slope_diff <= 0:
            intersections[key] = {
                "breakeven_tasks_1_server_unconstrained": None,
                "within_1_server_capacity": False,
                "cheaper_ranges": [],
            }
            continue

        x_cross_1 = (srv_fixed_1 - api_fixed) / slope_diff
        y_cross_1 = api_fixed + api_var * x_cross_1
        within_cap = x_cross_1 <= cap

        # Проверяем диапазоны на 1 и 2 серверах (до 2 * cap), где сервер дешевле API
        cheaper_ranges: list[dict[str, Any]] = []
        fixed_extra = srv["costs_rub"]["additional_server_fixed_rub"]
        for n_srv in (1, 2):
            lo_cap = (n_srv - 1) * cap
            hi_cap = n_srv * cap
            srv_fixed_n = srv_fixed_1 + (n_srv - 1) * fixed_extra
            x_n = (srv_fixed_n - api_fixed) / slope_diff
            start = max(lo_cap, x_n)
            if start < hi_cap:
                cheaper_ranges.append(
                    {
                        "servers": n_srv,
                        "from_tasks": int(math.ceil(start)),
                        "to_tasks": hi_cap,
                        "cross_cost_rub": round(api_fixed + api_var * x_n, 2) if x_n >= lo_cap else None,
                    }
                )

        intersections[key] = {
            "breakeven_tasks_1_server_unconstrained": int(math.ceil(x_cross_1)),
            "breakeven_monthly_rub_unconstrained": round(y_cross_1, 2),
            "within_1_server_capacity": within_cap,
            "cheaper_ranges_up_to_2_servers": cheaper_ranges,
        }

    return {
        "cheapest_api_model_key": cheapest_key,
        "cheapest_api_variable_rub": model_stats[cheapest_key]["costs"]["variable_cost_per_solved_rub"],
        "by_model": intersections,
    }


def plot_cost_comparison(
    model_stats: dict[str, Any],
    srv: dict[str, Any],
    breakevens: dict[str, Any],
    output_path: Path,
) -> None:
    """Построить единый график сравнения полных месячных расходов API и собственного сервера."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9

    cap = srv["performance"]["capacity_solved_tasks_per_month_1_server"]
    expected_x = SALON_WORKLOAD["expected_solved_tasks_per_month"]
    api_fixed = API_FIXED_COSTS["total_fixed_rub"]
    x_max = int(math.ceil(cap * 1.35 / 100_000) * 100_000)

    fig, ax = plt.subplots(figsize=(12.6, 6.9), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFBFC")

    colors = {
        "qwen3-14b": "#0F766E",             # teal — open-source API
        "gemini-2.5-flash-lite": "#2563EB", # blue — ultra-budget proprietary
        "gpt-4.1-mini": "#D97706",          # amber — mid-tier proprietary
        "gpt-4.1": "#DC2626",               # red — flagship proprietary
    }
    linestyles = {
        "qwen3-14b": "-",
        "gemini-2.5-flash-lite": "--",
        "gpt-4.1-mini": "-",
        "gpt-4.1": "-",
    }

    xs = np.linspace(0, x_max, 600)
    for key in DEFAULT_MODEL_KEYS:
        stats = model_stats[key]
        var_rub = stats["costs"]["variable_cost_per_solved_rub"]
        if var_rub is None:
            continue
        ys = api_fixed + var_rub * xs
        label = f"{stats['display_name']} (API: {var_rub:.4f} ₽/зад.)"
        ax.plot(xs, ys, label=label, color=colors[key], linestyle=linestyles[key], linewidth=2.2, zorder=3)

    # Линия собственного сервера со ступенькой при превышении предела мощности 1 сервера
    xs_s1 = np.linspace(0, cap, 250)
    ys_s1 = np.array([server_monthly_cost(x, srv) for x in xs_s1])
    xs_s2 = np.linspace(cap + 1, x_max, 120)
    ys_s2 = np.array([server_monthly_cost(x, srv) for x in xs_s2])
    srv_x = np.concatenate([xs_s1, [cap, cap + 1], xs_s2])
    srv_y = np.concatenate([ys_s1, [ys_s1[-1], ys_s2[0]], ys_s2])
    ax.plot(
        srv_x,
        srv_y,
        label="Свой сервер: 1× NVIDIA L40S 48 GB (Qwen3-14B FP8, ступенька = 2-й сервер)",
        color="#111827",
        linewidth=2.7,
        zorder=4,
    )

    # Вертикальные маркеры: ожидаемая нагрузка салона и предел мощности 1 сервера
    ax.axvline(expected_x, color="#7C3AED", linestyle=":", linewidth=1.7, zorder=2)
    ax.axvline(cap, color="#475569", linestyle="-.", linewidth=1.6, zorder=2)

    # Ограничиваем Y, чтобы зона до 2-го сервера, все пересечения и врезка не перекрывались
    y_at_cap_2srv = server_monthly_cost(cap + 1, srv)
    y_top = max(y_at_cap_2srv * 1.80, 210_000)
    ax.set_ylim(0, y_top)
    ax.set_xlim(0, x_max)

    # Подпись ожидаемой нагрузки и предела мощности
    ax.annotate(
        f"Ожидаемая нагрузка\nсалона: {expected_x:,} зад./мес".replace(",", " "),
        xy=(expected_x, y_top * 0.56),
        xytext=(x_max * 0.04, y_top * 0.60),
        fontsize=8.6,
        color="#5B21B6",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec="#C4B5FD", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.1),
    )

    ax.annotate(
        f"Предел мощности 1 сервера\n({cap:,} решённых зад./мес)\n→ далее нужен 2-й сервер".replace(",", " "),
        xy=(cap, y_at_cap_2srv * 0.96),
        xytext=(cap * 0.72, y_at_cap_2srv * 1.12),
        ha="center",
        fontsize=8.3,
        color="#1E293B",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F1F5F9", ec="#94A3B8", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2),
    )

    # Точки пересечения в пределах мощности 1 сервера
    for key in DEFAULT_MODEL_KEYS:
        info = breakevens["by_model"][key]
        if info.get("within_1_server_capacity"):
            xc = info["breakeven_tasks_1_server_unconstrained"]
            yc = info["breakeven_monthly_rub_unconstrained"]
            ax.scatter([xc], [yc], color=colors[key], edgecolor="white", s=72, linewidth=1.5, zorder=6)
            if xc < cap * 0.5:
                tx, ty = xc + x_max * 0.06, yc + y_top * 0.14
            else:
                tx, ty = xc - x_max * 0.34, yc + y_top * 0.13
            ax.annotate(
                f"Пересечение с {model_stats[key]['display_name']}\n≈ {xc:,} зад./мес ({yc:,.0f} ₽/мес)".replace(",", " "),
                xy=(xc, yc),
                xytext=(max(x_max * 0.03, tx), min(y_top * 0.60, ty)),
                fontsize=8.4,
                color=colors[key],
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=colors[key], lw=1.0),
                arrowprops=dict(arrowstyle="->", color=colors[key], lw=1.1),
            )

    # Явная аннотация, что Qwen3-14B API и самый дешёвый API ниже сервера во всём диапазоне мощности
    oss_var = model_stats["qwen3-14b"]["costs"]["variable_cost_per_solved_rub"]
    ax.annotate(
        "Qwen3-14B (API) и Gemini 2.5 Flash-Lite (API)\nдешевле своего сервера во всём диапазоне\nмощности 1–2 серверов (пересечения нет)",
        xy=(cap * 0.90, api_fixed + oss_var * (cap * 0.90)),
        xytext=(cap * 0.65, y_top * 0.13),
        fontsize=8.3,
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec="#5EEAD4", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1),
    )

    ax.set_title(
        "SalonFlow: полные месячные расходы на LLM-пайплайн (API vs собственный GPU-сервер, ₽/мес)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
        color="#0F172A",
    )
    ax.set_xlabel("Число решённых задач в месяц", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Полные расходы за месяц, ₽", fontsize=10.5, fontweight="bold", labelpad=8)

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}".replace(",", " ")))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y):,} ₽".replace(",", " ")))
    ax.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)

    # Врезка (zoom) для реального масштаба пилота салона (0 – 10 000 решённых задач/мес) в свободной правый-верхней зоне
    inset = ax.inset_axes([0.785, 0.67, 0.200, 0.25])
    inset.set_facecolor("white")
    xs_zoom = np.linspace(0, 10_000, 100)
    for key in DEFAULT_MODEL_KEYS:
        var_rub = model_stats[key]["costs"]["variable_cost_per_solved_rub"]
        if var_rub is not None:
            inset.plot(xs_zoom, api_fixed + var_rub * xs_zoom, color=colors[key], linestyle=linestyles[key], lw=1.7)
    inset.axvline(expected_x, color="#7C3AED", linestyle=":", lw=1.4)
    inset.set_xlim(0, 10_000)
    max_zoom_y = api_fixed + model_stats["gpt-4.1"]["costs"]["variable_cost_per_solved_rub"] * 10_000
    inset.set_ylim(0, max_zoom_y * 1.18)
    inset.set_title("Масштаб пилота (0–10 тыс. зад./мес)\nсервер ~64 тыс. ₽ выше", fontsize=7.5, fontweight="bold")
    inset.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}".replace(",", " ")))
    inset.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y):,} ₽".replace(",", " ")))
    inset.tick_params(labelsize=6.9)
    inset.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def build_summary(logs_dir: Path) -> dict[str, Any]:
    runs, calls = load_logs(logs_dir)
    if not runs or not calls:
        raise SystemExit(f"В каталоге {logs_dir} отсутствуют данные runs.csv или calls.jsonl.")

    model_stats = analyze_models(runs, calls)
    worked_example = build_worked_example(runs, calls)
    server_econ = compute_server_economics(model_stats["qwen3-14b"])
    breakevens = compute_breakevens(model_stats, server_econ)

    return {
        "currency": "RUB",
        "usd_to_rub": USD_TO_RUB,
        "usd_to_rub_date": USD_TO_RUB_DATE,
        "usd_to_rub_source": USD_TO_RUB_SOURCE,
        "quantile_method": QUANTILE_METHOD,
        "quantile_method_description": "Линейная интерполяция R-7 (numpy.percentile, method='linear')",
        "pipeline_settings": PIPELINE_SETTINGS,
        "salon_workload": SALON_WORKLOAD,
        "api_fixed_costs": API_FIXED_COSTS,
        "total_runs_logged": len(runs),
        "total_calls_logged": len(calls),
        "models": model_stats,
        "worked_example": worked_example,
        "server": server_econ,
        "breakevens": breakevens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR, help="Папка с runs.csv и calls.jsonl")
    parser.add_argument("--output-json", type=Path, default=SUMMARY_PATH, help="Путь к summary.json")
    parser.add_argument("--output-chart", type=Path, default=CHART_PATH, help="Путь к графику PNG")
    parser.add_argument("--check", action="store_true", help="Сверить пересчёт по журналу с опубликованным summary.json")
    args = parser.parse_args()

    summary = build_summary(args.logs_dir)

    if args.check:
        if not args.output_json.is_file():
            raise SystemExit(f"Не найден файл для сверки: {args.output_json}")
        stored = json.loads(args.output_json.read_text(encoding="utf-8"))
        if stored != summary:
            raise SystemExit("Пересчёт по журналу отличается от опубликованного economics/summary.json.")
        print(
            f"Сверка пройдена: все показатели по {summary['total_runs_logged']} запускам "
            f"и {summary['total_calls_logged']} вызовам совпадают с {args.output_json.name}."
        )
        return

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_cost_comparison(summary["models"], summary["server"], summary["breakevens"], args.output_chart)
    print(f"Сохранены {args.output_json} и {args.output_chart}.")


if __name__ == "__main__":
    main()
