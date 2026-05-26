"""Cross-encoder reranker.

Wraps a base retriever: pulls more first-stage candidates, then re-scores them
with a cross-encoder (bge-reranker-base) that reads (query, passage) jointly.
This is consistently the highest-leverage retrieval improvement on legal text:
the cross-encoder catches semantic matches that bi-encoders miss because it
attends across the two texts.
"""
from __future__ import annotations

import functools
import logging
from typing import Sequence

from ..data import Chunk
from .base import RetrievalResult, Retriever

log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder
    log.info("Loading cross-encoder: %s", model_name)
    return CrossEncoder(model_name)


class CrossEncoderReranker:
    def __init__(
        self,
        base: Retriever,
        *,
        model_name: str,
        first_stage_k: int = 50,
    ):
        self.base = base
        self.model_name = model_name
        self.first_stage_k = first_stage_k

    def search(self, query: str, k: int) -> Sequence[RetrievalResult]:
        candidates = list(self.base.search(query, self.first_stage_k))
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        ce = _load_cross_encoder(self.model_name)
        scores = ce.predict(pairs, show_progress_bar=False)
        reranked = sorted(
            zip(candidates, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )[:k]
        return [
            RetrievalResult(
                chunk=cand.chunk,
                score=float(score),
                components={**(cand.components or {}), "rerank": float(score)},
            )
            for cand, score in reranked
        ]
