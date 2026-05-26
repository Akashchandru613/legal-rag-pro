"""Retrieval metrics. All take a ranked list of chunk_ids and a mapping of
chunk_id -> relevance grade (0/1/2). 0 = not relevant.

These implementations are intentionally simple and pure-Python so unit tests
can pin them down. Compared against ranx/pytrec_eval before committing.
"""
from __future__ import annotations

import math
from typing import Sequence


def _gains(ranked: Sequence[str], judgments: dict[str, int], k: int) -> list[int]:
    return [judgments.get(cid, 0) for cid in ranked[:k]]


def recall_at_k(ranked: Sequence[str], judgments: dict[str, int], k: int) -> float:
    total_relevant = sum(1 for g in judgments.values() if g > 0)
    if total_relevant == 0:
        return 0.0
    hit = sum(1 for g in _gains(ranked, judgments, k) if g > 0)
    return hit / total_relevant


def mrr_at_k(ranked: Sequence[str], judgments: dict[str, int], k: int) -> float:
    for i, cid in enumerate(ranked[:k]):
        if judgments.get(cid, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def dcg_at_k(gains: Sequence[int], k: int) -> float:
    # Standard "Burges" DCG: (2^rel - 1) / log2(i + 2)
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked: Sequence[str], judgments: dict[str, int], k: int) -> float:
    gains = _gains(ranked, judgments, k)
    ideal = sorted(judgments.values(), reverse=True)[:k]
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(gains, k) / idcg
