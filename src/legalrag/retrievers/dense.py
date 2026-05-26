"""Dense retriever — FAISS inner-product index over normalized embeddings."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from ..data import Chunk
from ..embeddings import encode
from .base import RetrievalResult


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, model_name: str):
        assert embeddings.shape[0] == len(chunks), "embeddings/chunks length mismatch"
        self.chunks = chunks
        self.model_name = model_name
        dim = embeddings.shape[1]
        # IndexFlatIP + normalized vectors == cosine similarity. Exact, not ANN.
        # For the corpus sizes a portfolio project sees (<100k chunks) this is fine
        # and avoids the recall hit of an approximate index.
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    @classmethod
    def build(cls, chunks: list[Chunk], model_name: str) -> "DenseRetriever":
        embs = encode((c.text for c in chunks), model_name=model_name, show_progress=True)
        return cls(chunks, embs, model_name)

    def search(self, query: str, k: int) -> Sequence[RetrievalResult]:
        q_emb = encode([query], model_name=self.model_name)
        scores, idxs = self.index.search(q_emb, min(k, len(self.chunks)))
        out = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            out.append(RetrievalResult(
                chunk=self.chunks[i],
                score=float(score),
                components={"dense": float(score)},
            ))
        return out

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(dir_path / "faiss.index"))
        with open(dir_path / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_json(), ensure_ascii=False) + "\n")
        with open(dir_path / "meta.json", "w") as f:
            json.dump({"model_name": self.model_name}, f)

    @classmethod
    def load(cls, dir_path: Path) -> "DenseRetriever":
        index = faiss.read_index(str(dir_path / "faiss.index"))
        chunks: list[Chunk] = []
        with open(dir_path / "chunks.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(Chunk(**json.loads(line)))
        with open(dir_path / "meta.json") as f:
            model_name = json.load(f)["model_name"]
        obj = cls.__new__(cls)
        obj.chunks = chunks
        obj.index = index
        obj.model_name = model_name
        return obj
