"""Sparse BM25 vectors, computed in the client so local and cloud Qdrant behave the same."""

import asyncio
from collections import Counter
from collections.abc import Sequence

from fastembed import SparseEmbedding, SparseTextEmbedding

from shopassist.domain.models import SparseVector
from shopassist.retrieval.embedder import token_hash, tokenize

BM25_MODEL = "Qdrant/bm25"


class BM25Encoder:
    """fastembed's BM25 term weights; Qdrant applies IDF at query time (`modifier=IDF`)."""

    def __init__(self, model: SparseTextEmbedding) -> None:
        self._model = model

    @classmethod
    async def load(cls) -> BM25Encoder:
        """Load the model, downloading it on first use (cached in `FASTEMBED_CACHE_PATH`)."""
        return cls(await asyncio.to_thread(SparseTextEmbedding, BM25_MODEL))

    async def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        if not texts:
            return []
        # The ONNX/tokenizer work is CPU-bound and synchronous.
        embeddings = await asyncio.to_thread(lambda: list(self._model.embed(list(texts))))
        return [_to_sparse_vector(e) for e in embeddings]

    async def encode_query(self, text: str) -> SparseVector:
        # Query vectors weight each term once; Qdrant multiplies in the IDF.
        embeddings = await asyncio.to_thread(lambda: list(self._model.query_embed(text)))
        return _to_sparse_vector(embeddings[0])


class FakeSparseEncoder:
    """Offline encoder: hashed lowercased tokens with their counts, so exact model numbers match."""

    async def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [_term_counts(text) for text in texts]

    async def encode_query(self, text: str) -> SparseVector:
        return _term_counts(text)


def _to_sparse_vector(embedding: SparseEmbedding) -> SparseVector:
    # Query weights come back as integers; the domain type (and Qdrant) expect floats.
    return SparseVector(
        tuple(embedding.indices.tolist()), tuple(embedding.values.astype(float).tolist())
    )


def _term_counts(text: str) -> SparseVector:
    counts = Counter(token_hash(token) for token in tokenize(text))
    indices = sorted(counts)
    return SparseVector(tuple(indices), tuple(float(counts[i]) for i in indices))
