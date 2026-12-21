import re
from dataclasses import asdict, dataclass

from qdrant_client import QdrantClient, models

from .encoder import E5Encoder
from .routing import QueryPlan, normalize, plan_query


MODES = ("dense", "hybrid", "hybrid-rerank")
DEFAULT_MODE = "hybrid-rerank"
MIN_DENSE_SCORE = 0.83

STOP_WORDS = set(
    "а без бы в во вы где до за и из или как к ко ли мне можно мы на надо не него нет "
    "но ну о об он она от по под при с со так там то у что это я".split()
)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", normalize(text))) - STOP_WORDS


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str
    service_id: str | None
    topic: str
    source: str


@dataclass(frozen=True)
class ContextResult:
    status: str
    chunks: list[Chunk]
    reason: str | None = None
    best_dense_score: float | None = None


class ContextSearch:
    """Индекс синтетической базы в памяти процесса."""

    collection = "salonflow_knowledge"

    def __init__(self, client: QdrantClient, encoder: E5Encoder, chunks: list[Chunk]):
        if not chunks or len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Нужны фрагменты с уникальными идентификаторами.")

        self.client = client
        self.encoder = encoder
        self.service_ids = {chunk.service_id for chunk in chunks if chunk.service_id}
        passages = [f"{chunk.title}\n{chunk.text}" for chunk in chunks]
        vocabulary = sorted(_words(" ".join(passages)))
        self.word_ids = {word: index for index, word in enumerate(vocabulary)}
        vectors = encoder.passages(passages)

        client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "lexical": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        client.upsert(
            collection_name=self.collection,
            points=[
                models.PointStruct(
                    id=index,
                    vector={"dense": dense, "lexical": self._sparse(passage)},
                    payload=asdict(chunk),
                )
                for index, (chunk, passage, dense) in enumerate(
                    zip(chunks, passages, vectors, strict=True)
                )
            ],
        )

    def _sparse(self, text: str) -> models.SparseVector:
        indices = sorted(self.word_ids[word] for word in _words(text) if word in self.word_ids)
        return models.SparseVector(indices=indices, values=[1.0] * len(indices))

    def get_salon_context(
        self,
        query: str,
        *,
        service_id: str | None = None,
        top_k: int = 3,
        mode: str = DEFAULT_MODE,
        min_dense_score: float = MIN_DENSE_SCORE,
        query_vector: list[float] | None = None,
    ) -> ContextResult:
        """Собрать контекст и вернуть статус для следующего шага приложения."""
        query = query.strip()
        if not query:
            return ContextResult("needs_clarification", [], "empty_query")
        if top_k < 1:
            raise ValueError("top_k должен быть положительным числом.")
        if mode not in MODES:
            raise ValueError(f"Неизвестный режим: {mode}")

        plan = plan_query(query, service_id)
        if plan.status:
            return ContextResult(plan.status, [], plan.reason)
        if service_id is not None and service_id not in self.service_ids:
            return ContextResult("no_match", [], "unknown_service_id")

        query_filter = None
        if plan.services:
            query_filter = models.Filter(
                should=[
                    models.FieldCondition(
                        key="service_id", match=models.MatchAny(any=sorted(plan.services))
                    ),
                    models.IsNullCondition(is_null=models.PayloadField(key="service_id")),
                ]
            )

        dense = query_vector if query_vector is not None else self.encoder.query(query)
        pool_size = max(12, 2 * top_k)
        dense_points = self.client.query_points(
            collection_name=self.collection,
            query=dense,
            using="dense",
            query_filter=query_filter,
            limit=pool_size,
            with_payload=True,
        ).points
        best_score = dense_points[0].score if dense_points else None
        if best_score is None or best_score < min_dense_score:
            return ContextResult("no_match", [], "weak_retrieval_evidence", best_score)

        points = dense_points
        lexical = self._sparse(query) if mode != "dense" else None
        if lexical is not None and lexical.indices:
            points = self.client.query_points(
                collection_name=self.collection,
                prefetch=[
                    models.Prefetch(query=dense, using="dense", filter=query_filter, limit=pool_size),
                    models.Prefetch(
                        query=lexical, using="lexical", filter=query_filter, limit=pool_size
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=pool_size if mode == "hybrid-rerank" else top_k,
                with_payload=True,
            ).points
        candidates = [Chunk(**point.payload) for point in points]
        if mode == "hybrid-rerank":
            candidates = _rerank(candidates, plan)
        return ContextResult("ok", candidates[:top_k], best_dense_score=best_score)


def _rerank(chunks: list[Chunk], plan: QueryPlan) -> list[Chunk]:
    if plan.article:
        article_words = _words(plan.article)
        exact = [chunk for chunk in chunks if article_words <= _words(f"{chunk.title} {chunk.text}")]
        if exact:
            return exact

    def matches(chunk: Chunk) -> bool:
        if chunk.topic not in plan.topics:
            return False
        return not plan.services or chunk.service_id is None or chunk.service_id in plan.services

    preferred = [chunk for chunk in chunks if matches(chunk)]
    if not preferred:
        return chunks
    if not plan.compound and plan.topics <= {chunk.topic for chunk in preferred} and plan.services <= {
        chunk.service_id for chunk in preferred
    }:
        return preferred
    return preferred + [chunk for chunk in chunks if not matches(chunk)]
