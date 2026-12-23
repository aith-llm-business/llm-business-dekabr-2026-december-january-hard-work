"""Зафиксированные бизнес-допущения, конфигурация сервера и источники цен (2026-12-23)."""

from __future__ import annotations

# --- 1. Оценка месячной нагрузки салона (из описания процесса SalonFlow в README.md) ---
SALON_WORKLOAD = {
    "masters_count": 5,
    "visits_per_master_per_day": 6,
    "working_days_per_month": 30,
    "monthly_visits": 900,  # 5 * 6 * 30
    "tasks_per_visit_cycle": 3.5,  # запись/уточнение + подготовка/перенос + сбор отзыва
    "non_converting_inquiries_per_month": 450,  # ~15% обращений без состоявшегося визита
    "expected_solved_tasks_per_month": 3_600,  # 900 * 3.5 + 450 = 3 600 решённых задач/мес
    "working_hours_per_day": 12,  # 09:00–21:00
    "peak_to_average_ratio": 3.0,  # дневные пики нагрузки (обед / вечер) относительно среднего часа
    "rationale": (
        "Небольшой салон красоты из 5 мастеров: ~6 визитов в день на мастера × 30 дней = 900 визитов/мес. "
        "На каждый визит по 5 шагам процесса из README.md приходится в среднем 3,5 обращения к ассистенту "
        "(вопрос и запись, подготовка/уход или перенос, обратная связь после визита) плюс ~450 обращений, "
        "не завершившихся визитом. Итого: 3 600 решённых задач в месяц (~120 задач/день)."
    ),
}

# --- 2. Фиксированные месячные расходы при работе по API (₽/мес) ---
API_FIXED_COSTS = {
    "vps_app_and_retrieval_rub": 1_249.0,  # FirstVDS «VDS-Разгон»: 2 vCPU, 4 ГБ RAM, NVMe (SalonFlow + Qdrant + E5 ONNX)
    "external_shared_services_rub": 350.0,  # Резервное облачное хранилище бэкапов (от 300 ₽/мес) + домен/SSL/мониторинг (50 ₽/мес)
    "total_fixed_rub": 1_599.0,
    "sources": {
        "vps": {
            "label": "FirstVDS — тариф «VDS-Разгон» (2 vCPU, 4 ГБ RAM, NVMe, Москва)",
            "price_rub_per_month": 1_249.0,
            "url": "https://firstvds.ru/products/vds_vps_hosting",
            "checked_date": "2026-12-23",
        },
        "backups_and_domain": {
            "label": "Облачное хранилище бэкапов (от 300 ₽/мес) + домен/SSL (50 ₽/мес)",
            "price_rub_per_month": 350.0,
            "url": "https://firstvds.ru/products/vds_vps_hosting",
            "checked_date": "2026-12-23",
        },
    },
}

# --- 3. Архитектура Qwen/Qwen3-14B-FP8 (из Hugging Face config.json, проверено 2026-12-23) ---
QWEN3_14B_ARCH = {
    "hf_repo_bf16": "Qwen/Qwen3-14B",
    "hf_repo_fp8": "Qwen/Qwen3-14B-FP8",
    "hf_commit_bf16": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "hf_commit_fp8": "9a283b4a5efbc09ce247e0ae5b02b744739e525a",
    "license": "Apache-2.0",
    "license_url": "https://huggingface.co/Qwen/Qwen3-14B/blob/main/LICENSE",
    "weights_url": "https://huggingface.co/Qwen/Qwen3-14B",
    "weights_fp8_url": "https://huggingface.co/Qwen/Qwen3-14B-FP8",
    "params_billions": 14.77,
    "bf16_weights_gib": 27.51,
    "fp8_weights_gib": 15.21,  # 16.33 GB safetensors
    "fp8_weights_gb": 16.33,
    "num_hidden_layers": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "kv_bytes_per_token_bf16": 2 * 40 * 8 * 128 * 2,  # 163 840 B = 160 KiB/token
    "kv_bytes_per_token_fp8": 2 * 40 * 8 * 128 * 1,   # 81 920 B = 80 KiB/token
    "max_position_embeddings": 40_960,
}

# --- 4. Конфигурация и TCO собственного GPU-сервера для Qwen/Qwen3-14B-FP8 ---
# Выбрана 1× NVIDIA L40S 48 GB (а не L4 24 GB): на L4 (300 ГБ/с) чтение 16,33 ГБ весов даёт
# физический потолок single-stream декодинга ~18,4 ток/с (~14–16 ток/с реально -> 8–10 с на ответ),
# тогда как L40S (864 ГБ/с, 48 ГБ ECC, 733 TFLOPS FP8) даёт ~45 ток/с single-stream (~2,5–3 с)
# и высокий батчевый throughput при огромном запасе KV-кэша.
SERVER_CONFIG = {
    "name": "2U GPU-сервер (1× NVIDIA L40S 48 GB, vLLM FP8)",
    "gpu_name": "NVIDIA L40S 48GB GDDR6 ECC PCIe Gen4 x16 (350W TDP, 864 GB/s)",
    "gpu_vram_gib": 48.0,
    "gpu_bandwidth_gb_s": 864.0,
    "gpu_fp8_tflops_dense": 733.0,
    "gpu_memory_utilization": 0.92,  # vLLM --gpu-memory-utilization 0.92 -> 44.16 GiB доступно
    "vllm_runtime_overhead_gib": 2.50,  # CUDA-контекст, графы и активации
    "bom_rub": [
        {
            "item": "GPU NVIDIA L40S 48GB GDDR6 ECC (900-2G133-0080-000, Passive 350W)",
            "qty": 1,
            "unit_price_rub": 969_629.0,
            "total_rub": 969_629.0,
            "url": "https://shop.nag.ru/catalog/31464.komplektuyuschie-dlya-serverov-i-shd/23693.videokarty",
        },
        {
            "item": "Серверная 2U-платформа SNR-SR2312RS (Xeon Gen3, PCIe 4.0, DDR4, 1+1 БП)",
            "qty": 1,
            "unit_price_rub": 222_165.0,
            "total_rub": 222_165.0,
            "url": "https://shop.nag.ru/catalog/31931.servery",
        },
        {
            "item": "Процессор Intel Xeon Silver 4314 (16 ядер, 2.4 ГГц, 135W, PCIe 4.0 x64, б/н юрлицам)",
            "qty": 1,
            "unit_price_rub": 81_127.0,
            "total_rub": 81_127.0,
            "url": "https://www.nix.ru/autocatalog/intel/CPU-Intel-Xeon-Silver-4314-24-GHz-16core-20-plus-24Mb-135W-104-GT-s-LGA4189_526683.html",
        },
        {
            "item": "Память 32GB Samsung 3200MHz DDR4 ECC Reg RDIMM (M393A4K40DB3-CWE)",
            "qty": 2,
            "unit_price_rub": 65_216.0,
            "total_rub": 130_432.0,
            "url": "https://shop.nag.ru/catalog/31464.komplektuyuschie-dlya-serverov-i-shd/02271.servernaya-operativnaya-pamyat",
        },
        {
            "item": "Накопитель 960GB Kingston DC2000B Enterprise M.2 NVMe (RAID1)",
            "qty": 2,
            "unit_price_rub": 41_368.0,
            "total_rub": 82_736.0,
            "url": "https://shop.nag.ru/catalog/31464.komplektuyuschie-dlya-serverov-i-shd/33568.servernye-ssd",
        },
    ],
    "useful_life_months": 36,
    # OPEX: разделяем постоянные и зависящие от нагрузки затраты
    "colocation_rack_and_net_fixed_rub_per_month": 5_000.0,  # 2U стойко-место + порт 100 Мбит/с + IPv4 (без счётчика ЭЭ; ориентир по ЦОД Datahouse Москва)
    "electricity_rub_per_kwh_incl_vat": 10.20,  # Мосэнергосбыт 1 ЦК СН2 (~8.50 ₽ без НДС × 1.20 НДС)
    "datacenter_pue": 1.40,  # Типовой PUE коммерческого ЦОД Tier III в Москве
    "idle_power_w": 200.0,  # 24/7 базовое потребление сервера в простое (CPU+RAM+БП+GPU idle)
    "incremental_active_gpu_power_w": 350.0,  # Дополнительное потребление GPU+CPU при активной генерации под нагрузкой (итого 550W peak)
    "hours_per_month": 730.0,
    "admin_first_server_rub_per_month": 15_000.0,  # ~6 ч/мес системного/MLOps администрирования, обновления vLLM, мониторинга и ЗИП-резерва
    "admin_additional_server_rub_per_month": 5_000.0,  # Предельные расходы на администрирование каждого дополнительного узла
    "external_shared_services_rub_per_month": 350.0,  # Внешние бэкапы + домен/SSL/мониторинг (остаются и при локальном запуске)
    # Производительность (опубликованный ориентир Red Hat MLPerf Inference v5.1 на 1× L40S FP8):
    # Llama-3.1-8B FP8 (vLLM 0.10.0, Server scenario под SLA задержки): 1 207.14 output tok/s (Offline: 1 642.22 tok/s).
    # Масштабирование к Qwen3-14B-FP8 (14.77B vs 8.03B параметров -> коэффициент 0.544) с запасом 0.85 на 40 слоёв и длину промпта:
    # 1207.14 * (8.03 / 14.77) * 0.85 ≈ 558 -> принимаем консервативно 550 output tok/s под интерактивным SLA.
    "benchmark_ref_model": "Llama-3.1-8B (FP8, vLLM 0.10.0, 1× NVIDIA L40S 48GB)",
    "benchmark_ref_server_output_tok_s": 1_207.14,
    "benchmark_ref_offline_output_tok_s": 1_642.22,
    "benchmark_ref_url": "https://www.redhat.com/en/blog/efficient-and-reproducible-llm-inference-red-hat-mlperf-inference-v51-results",
    "sustained_sla_output_tok_s": 550.0,
    "optimistic_output_tok_s": 656.0,  # Чувствительность без доп. запаса 0.85
    "sources": {
        "nvidia_l40s_specs": "https://www.nvidia.com/en-us/data-center/l40s/",
        "nvidia_l4_specs": "https://www.nvidia.com/en-us/data-center/l4/",
        "mlperf_vllm_l40s": "https://www.redhat.com/en/blog/efficient-and-reproducible-llm-inference-red-hat-mlperf-inference-v51-results",
        "colocation_moscow": "https://datahouse.ru/colocation/",
        "electricity_moscow": "https://ess-energy.ru/tarify/moskovskaya-oblast",
    },
}
