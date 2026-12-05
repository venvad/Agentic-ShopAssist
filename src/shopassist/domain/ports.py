"""Interfaces implemented by `retrieval` and `infra`, each with a real and an offline fake."""

from collections.abc import Sequence
from typing import Protocol

from shopassist.domain.models import SparseVector


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one dense vector per text, in input order."""
        ...


class SparseEncoder(Protocol):
    async def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        """Return one sparse vector per document, in input order."""
        ...
