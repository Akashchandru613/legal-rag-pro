"""Hybrid retriever: fuses BM25 + dense via Reciprocal Rank Fusion.

Why RRF over weighted score sums:
  - BM25 and cosine live on different scales; weighted sums require tuning and
    are brittle across corpora.
  - RRF only cares about RANK, not score magnitude. It's the standard hybrid
    fusion method (Cormack, Clarke, Buettcher 2009) and ships in Elastic, OpenSearch,
    Vespa, etc. for exactly this reason.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from ..data import Chunk
from .base import RetrievalResult, Retriever


class HybridRetriever:
    def __init__(self, bm25: Retriever, dense: Retriever, *, rrf_k: int = 60, first_stage_k: int = 50):
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.first_stage_k = first_stage_k

    def search(self, query: str, k: int) -> Sequence[RetrievalResult]:
        bm25_hits = list(self.bm25.search(query, self.first_stage_k))
        dense_hits = list(self.dense.search(query, self.first_stage_k))

        # RRF: score(d) = sum_over_retrievers 1 / (k + rank(d))
        rrf_scores: dict[str, float] = defaultdict(float)
        components: dict[str, dict[str, float]] = defaultdict(dict)
        chunks: dict[str, Chunk] = {}

        for rank, hit in enumerate(bm25_hits):
            cid = hit.chunk.chunk_id
            rrf_scores[cid] += 1.0 / (self.rrf_k + rank + 1)
            components[cid]["bm25_rank"] = float(rank + 1)
            components[cid]["bm25_score"] = hit.score
            chunks[cid] = hit.chunk

        for rank, hit in enumerate(dense_hits):
            cid = hit.chunk.chunk_id
            rrf_scores[cid] += 1.0 / (self.rrf_k + rank + 1)
            components[cid]["dense_rank"] = float(rank + 1)
            components[cid]["dense_score"] = hit.score
            chunks[cid] = hit.chunk

        # Sort by fused score and return top-k.
        ordered = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [
            RetrievalResult(
                chunk=chunks[cid],
                score=score,
                components={**components[cid], "rrf": score},
            )
            for cid, score in ordered
        ]
