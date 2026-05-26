"""BM25 lexical retriever — fast, no ML, surprisingly strong baseline."""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Sequence

from rank_bm25 import BM25Okapi

from ..data import Chunk
from .base import RetrievalResult


# Very conservative tokenizer — lowercase + keep alphanumeric runs. Good enough
# for English legal text and matches what rank-bm25 expects.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        tokenized = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, k: int) -> Sequence[RetrievalResult]:
        scores = self.bm25.get_scores(_tokenize(query))
        # argpartition is O(n) vs full sort — matters once corpus > ~50k chunks.
        if k >= len(scores):
            top = scores.argsort()[::-1]
        else:
            partitioned = scores.argpartition(-k)[-k:]
            top = partitioned[scores[partitioned].argsort()[::-1]]
        return [
            RetrievalResult(
                chunk=self.chunks[i],
                score=float(scores[i]),
                components={"bm25": float(scores[i])},
            )
            for i in top
        ]

    # Persistence — we pickle because rank-bm25 has no native save format.
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "bm25": self.bm25}, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Retriever":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls.__new__(cls)
        obj.chunks = state["chunks"]
        obj.bm25 = state["bm25"]
        return obj
