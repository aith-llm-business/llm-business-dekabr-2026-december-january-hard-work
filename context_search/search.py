import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient, models
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion

from .routing import QueryPlan, normalize, plan_query

if TYPE_CHECKING:
    from .encoder import E5Encoder


MODES = ("dense", "hybrid", "hybrid-rerank")
DEFAULT_MODE = "hybrid-rerank"
MIN_DENSE_SCORE = 0.83
SCORE_DECIMALS = 5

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

    def __init__(
        self,
        client: QdrantClient,
        encoder: "E5Encoder | None",
        chunks: list[Chunk],
        *,
        document_vectors: list[list[float]] | None = None,
    ):
        if not chunks or len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Нужны фрагменты с уникальными идентификаторами.")

        self.client = client
        self.encoder = encoder
        self.chunk_count = len(chunks)
        self.service_ids = {chunk.service_id for chunk in chunks if chunk.service_id}
        passages = [f"{chunk.title}\n{chunk.text}" for chunk in chunks]
        vocabulary = sorted(_words(" ".join(passages)))
        self.word_ids = {word: index for index, word in enumerate(vocabulary)}
        if document_vectors is None:
            if encoder is None:
                raise ValueError("Для индекса нужен энкодер или плотные векторы документов.")
            document_vectors = encoder.passages(passages)
        if len(document_vectors) != len(chunks):
            raise ValueError("Число плотных векторов должно совпадать с числом документов.")

        client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=len(document_vectors[0]), distance=models.Distance.COSINE
                )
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
                    zip(chunks, passages, document_vectors, strict=True)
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

        if query_vector is None:
            if self.encoder is None:
                raise ValueError("Для запроса нужен энкодер или плотный вектор.")
            query_vector = self.encoder.query(query)
        pool_size = max(12, 2 * top_k)
        dense_points = self._rank(query_vector, "dense", query_filter, pool_size)
        best_score = round(dense_points[0].score, SCORE_DECIMALS) if dense_points else None
        if best_score is None or best_score < min_dense_score:
            return ContextResult("no_match", [], "weak_retrieval_evidence", best_score)

        points = dense_points
        lexical = self._sparse(query) if mode != "dense" else None
        if lexical is not None and lexical.indices:
            lexical_points = self._rank(lexical, "lexical", query_filter, pool_size)
            points = reciprocal_rank_fusion(
                [dense_points, lexical_points],
                limit=pool_size if mode == "hybrid-rerank" else top_k,
            )
        candidates = [Chunk(**point.payload) for point in points]
        if mode == "hybrid-rerank":
            candidates = _rerank(candidates, plan)
        return ContextResult("ok", candidates[:top_k], best_dense_score=best_score)

    def _rank(
        self,
        query: list[float] | models.SparseVector,
        using: str,
        query_filter: models.Filter | None,
        limit: int,
    ) -> list[models.ScoredPoint]:
        # Корпус маленький: у точек с равным баллом порядок задаёт ID до отсечения списка.
        points = self.client.query_points(
            collection_name=self.collection,
            query=query,
            using=using,
            query_filter=query_filter,
            limit=self.chunk_count,
            with_payload=True,
        ).points
        return sorted(points, key=lambda point: (-round(point.score, SCORE_DECIMALS), point.id))[:limit]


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
