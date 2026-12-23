"""CLI для одиночного запуска сквозного пайплайна SalonFlow."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient

from context_search.encoder import E5Encoder
from context_search.search import DEFAULT_MODE, MODES, Chunk, ContextSearch
from economics.models import MODELS, get_openrouter_api_key

from .client import OpenRouterClient
from .runner import SalonFlowPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Выполнить сквозной запуск SalonFlow (сборка контекста + LLM по OpenRouter API)."
    )
    parser.add_argument("query", help="Сообщение клиента")
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="qwen3-14b",
        help="Короткий идентификатор модели из каталога economics/models.py",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Локальная папка Xenova/multilingual-e5-small (tokenizer.json и onnx/model_quantized.onnx)",
    )
    parser.add_argument("--service-id", help="Идентификатор услуги, если известен заранее")
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE, help="Режим поиска контекста")
    args = parser.parse_args()

    spec = MODELS[args.model]
    api_key = get_openrouter_api_key()

    knowledge_path = Path(__file__).resolve().parent.parent / "context_search" / "knowledge.json"
    records = json.loads(knowledge_path.read_text(encoding="utf-8"))
    chunks = [Chunk(source="context_search/knowledge.json", **record) for record in records]

    qdrant = QdrantClient(":memory:")
    try:
        search = ContextSearch(qdrant, E5Encoder(args.model_dir), chunks)
        with OpenRouterClient(api_key) as llm:
            pipe = SalonFlowPipeline(search, llm, search_mode=args.mode)
            result = pipe.run(args.query, spec, service_id=args.service_id)
    finally:
        qdrant.close()

    payload = {
        "model": spec.openrouter_id,
        "provider": spec.provider_name,
        "retrieval": {
            "status": result.retrieval.status,
            "reason": result.retrieval.reason,
            "chunk_ids": [c.chunk_id for c in result.retrieval.chunks],
            "duration_s": round(result.retrieval_s, 4),
        },
        "llm": {
            "api_calls": result.api_calls,
            "duration_s": round(result.llm_s, 4),
            "input_tokens": result.input_tokens,
            "cached_input_tokens": result.cached_input_tokens,
            "output_tokens": result.output_tokens,
            "total_tokens": result.total_tokens,
            "tariff_cost_usd": round(result.tariff_cost_usd, 8) if result.tariff_cost_usd is not None else None,
            "error": result.error,
        },
        "total_duration_s": round(result.total_duration_s, 4),
        "output": result.output.to_dict() if result.output else None,
        "calls": [asdict(call) for call in result.calls],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
