import argparse
import json
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient

from .encoder import E5Encoder
from .search import DEFAULT_MODE, MODES, Chunk, ContextSearch


def main():
    parser = argparse.ArgumentParser(description="Собрать контекст для вопроса клиента SalonFlow.")
    parser.add_argument("query", help="Вопрос клиента")
    parser.add_argument("--model-dir", type=Path, required=True, help="Локальная папка multilingual-e5-small")
    parser.add_argument("--service-id", help="Идентификатор услуги, если она известна")
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE, help="Режим поиска")
    parser.add_argument("--dense-only", action="store_true", help="Сокращение для --mode dense")
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("Вопрос клиента должен содержать текст.")

    knowledge = Path(__file__).with_name("knowledge.json")
    records = json.loads(knowledge.read_text(encoding="utf-8"))
    chunks = [Chunk(source="context_search/knowledge.json", **record) for record in records]

    client = QdrantClient(":memory:")
    try:
        search = ContextSearch(client, E5Encoder(args.model_dir), chunks)
        context = search.get_salon_context(
            args.query, service_id=args.service_id, mode="dense" if args.dense_only else args.mode
        )
    finally:
        client.close()

    print(json.dumps(asdict(context), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
