"""Hybrid retrieval on Qdrant: dense vectors + BM25, fused with RRF, then reranked."""

import math
import re
import threading
import uuid
from collections import Counter
from contextlib import nullcontext
from typing import Literal, Protocol
from zlib import crc32

from qdrant_client import QdrantClient
from qdrant_client import models as q

from .config import Settings
from .models import Chunk, Contract

Mode = Literal["dense", "sparse", "hybrid"]

# Constant for merging rewritten queries. The usual 60 favours clauses that are mediocre for every
# query. Zero lets a clause that is best for one query win, and did best on CUAD (evals/cuad.py).
RRF_K = 0

STOPWORDS = frozenset(
    "a an and any are as at be been but by can do does for from has have how if in into is it its "
    "may much not of on or our shall such than that the their then there these they this to under "
    "was we what when where which who will with would you your".split()
)


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


def _stem(token: str) -> str:
    """Deliberately crude: just enough to match plurals and common verb forms."""
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and not token.endswith("ss") and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token.rstrip("e") if len(token) > 4 else token


def _sparse(weights: dict[str, float]) -> q.SparseVector:
    merged: dict[int, float] = {}
    for token, weight in weights.items():
        key = crc32(token.encode())
        merged[key] = merged.get(key, 0.0) + weight
    return q.SparseVector(indices=list(merged), values=list(merged.values()))


def bm25_document(
    text: str, k1: float = 1.2, b: float = 0.75, avg_len: float = 40
) -> q.SparseVector:
    """Term-frequency half of BM25. Qdrant supplies the IDF half at query time."""
    tokens = tokenize(text)
    norm = k1 * (1 - b + b * len(tokens) / avg_len)
    return _sparse({t: n * (k1 + 1) / (n + norm) for t, n in Counter(tokens).items()})


def bm25_query(text: str) -> q.SparseVector:
    return _sparse(dict.fromkeys(tokenize(text), 1.0))


class Embedder(Protocol):
    name: str
    size: int

    def documents(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


class FastEmbedder:
    def __init__(
        self, model: str, cache_dir: str | None = None, threads: int | None = None
    ) -> None:
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model, cache_dir=cache_dir, threads=threads)
        self.size = self._model.embedding_size

    def documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class OfflineEmbedder:
    """Hashed character trigrams. Deterministic and download-free, but not semantic."""

    name = "offline-trigram"
    size = 512

    def documents(self, texts: list[str]) -> list[list[float]]:
        return [self.query(text) for text in texts]

    def query(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for token in tokenize(text):
            padded = f"#{token}#"
            for i in range(len(padded) - 2):
                vector[crc32(padded[i : i + 3].encode()) % self.size] += 1.0
        length = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / length for v in vector]


class Reranker(Protocol):
    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class FastReranker:
    def __init__(
        self, model: str, cache_dir: str | None = None, threads: int | None = None
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model, cache_dir=cache_dir, threads=threads)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return list(self._model.rerank(query, texts))


class ContractIndex:
    def __init__(
        self,
        client: QdrantClient,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        candidates: int = 20,
        embedded: bool = False,
        mode: Mode = "hybrid",
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._reranker = reranker
        self._candidates = candidates
        self._mode = mode
        # Embedded Qdrant is not thread-safe; a Qdrant server needs no lock.
        self._lock = threading.Lock() if embedded else nullcontext()
        # Vectors from different models must never share a collection.
        slug = re.sub(r"[^a-z0-9]+", "-", embedder.name.lower()).strip("-")
        self._collection = f"contracts-{slug}"
        self._ensure_collection(embedded)

    def _ensure_collection(self, embedded: bool) -> None:
        if self._client.collection_exists(self._collection):
            return
        self._client.create_collection(
            self._collection,
            vectors_config={
                "dense": q.VectorParams(size=self._embedder.size, distance=q.Distance.COSINE)
            },
            sparse_vectors_config={"bm25": q.SparseVectorParams(modifier=q.Modifier.IDF)},
        )
        if not embedded:
            for field, schema in (
                ("contract_id", q.PayloadSchemaType.KEYWORD),
                ("index", q.PayloadSchemaType.INTEGER),
            ):
                self._client.create_payload_index(self._collection, field, schema)

    @staticmethod
    def _only(contract_id: str) -> q.Filter:
        match = q.MatchValue(value=contract_id)
        return q.Filter(must=[q.FieldCondition(key="contract_id", match=match)])

    def add(self, contract: Contract, chunks: list[Chunk]) -> None:
        texts = [chunk.search_text for chunk in chunks]
        points = [
            q.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_OID, f"{contract.id}:{chunk.index}")),
                vector={"dense": dense, "bm25": bm25_document(text)},
                payload=chunk.model_dump() | {"contract": contract.model_dump()},
            )
            for chunk, text, dense in zip(
                chunks, texts, self._embedder.documents(texts), strict=True
            )
        ]
        with self._lock:
            # Point ids are deterministic, so uploading the same file again changes nothing.
            self._client.upload_points(self._collection, points, wait=True)

    def contracts(self, contract_id: str | None = None) -> list[Contract]:
        first = q.FieldCondition(key="index", match=q.MatchValue(value=0))
        only = self._only(contract_id).must if contract_id else []
        found, offset = [], None
        while True:
            with self._lock:
                points, offset = self._client.scroll(
                    self._collection,
                    scroll_filter=q.Filter(must=[first, *only]),
                    limit=100,
                    offset=offset,
                )
            found += [Contract(**point.payload["contract"]) for point in points]
            if offset is None:
                return sorted(found, key=lambda c: c.title)

    def search(
        self,
        contract_id: str,
        query: str,
        limit: int = 5,
        mode: Mode | None = None,
        rerank: bool = True,
    ) -> list[Chunk]:
        mode = mode or self._mode
        reranker = self._reranker if rerank else None
        pool = max(limit, self._candidates)
        only = self._only(contract_id)
        prefetch = []
        if mode != "sparse":
            dense = self._embedder.query(query)
            prefetch.append(q.Prefetch(query=dense, using="dense", filter=only, limit=pool))
        if mode != "dense":
            sparse = bm25_query(query)
            if sparse.indices:
                prefetch.append(q.Prefetch(query=sparse, using="bm25", filter=only, limit=pool))
        if not prefetch:
            return []
        with self._lock:
            points = self._client.query_points(
                self._collection,
                prefetch=prefetch,
                query=q.FusionQuery(fusion=q.Fusion.RRF),
                limit=pool if reranker else limit,
            ).points
        chunks = [Chunk(**point.payload) for point in points]
        if reranker and chunks:
            scores = reranker.scores(query, [chunk.search_text for chunk in chunks])
            ranked = sorted(zip(scores, chunks, strict=True), key=lambda pair: -pair[0])
            chunks = [chunk for _, chunk in ranked]
        return chunks[:limit]

    def search_many(
        self,
        contract_id: str,
        queries: list[str],
        limit: int = 5,
        mode: Mode | None = None,
        rerank: bool = True,
        rrf_k: int = RRF_K,
    ) -> list[Chunk]:
        """Searches with every query and merges the rankings with reciprocal rank fusion."""
        if len(queries) == 1:
            return self.search(contract_id, queries[0], limit, mode, rerank)
        scores: dict[int, float] = {}
        chunks: dict[int, Chunk] = {}
        for query in queries:
            found = self.search(contract_id, query, max(limit, self._candidates), mode, rerank)
            for rank, chunk in enumerate(found, 1):
                chunks[chunk.index] = chunk
                scores[chunk.index] = scores.get(chunk.index, 0.0) + 1 / (rrf_k + rank)
        best = sorted(scores, key=lambda index: -scores[index])
        return [chunks[index] for index in best[:limit]]

    def close(self) -> None:
        self._client.close()


def build_index(settings: Settings, *, in_memory: bool = False) -> ContractIndex:
    if settings.embedder == "fastembed":
        cache, threads = settings.model_cache, settings.model_threads
        embedder: Embedder = FastEmbedder(settings.dense_model, cache, threads)
        reranker = FastReranker(settings.rerank_model, cache, threads) if settings.rerank else None
    else:
        embedder, reranker = OfflineEmbedder(), None
    embedded = in_memory or not settings.qdrant_url
    if in_memory:
        client = QdrantClient(":memory:")
    elif embedded:
        client = QdrantClient(path=settings.qdrant_path, force_disable_check_same_thread=True)
    else:
        client = QdrantClient(url=settings.qdrant_url)
    return ContractIndex(
        client,
        embedder,
        reranker,
        candidates=settings.candidates,
        embedded=embedded,
        mode=settings.search_mode,
    )
