"""Common types and a tiny protocol every retriever implements."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from ..data import Chunk


@dataclass(frozen=True)
class RetrievalResult:
    chunk: Chunk
    score: float
    # Per-retriever component scores — useful for debugging and ablation.
    components: dict[str, float] | None = None


class Retriever(Protocol):
    """Anything that maps a query string to a ranked list of RetrievalResult."""

    def search(self, query: str, k: int) -> Sequence[RetrievalResult]: ...
