"""Corpus loading & chunking.

A "document" is a single court opinion (or any long legal text). A "chunk" is a
sub-passage of a document — what retrievers actually score over. Every chunk
carries a stable id so eval judgments stay valid across rebuilds.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True)
class Chunk:
    chunk_id: str       # stable hash — survives reindexing
    doc_id: str         # parent document id (e.g. CourtListener opinion id)
    text: str
    title: str | None = None
    court: str | None = None
    date: str | None = None
    url: str | None = None
    chunk_index: int = 0   # ordinal within the parent doc

    def to_json(self) -> dict:
        return asdict(self)


def _stable_chunk_id(doc_id: str, chunk_index: int, text: str) -> str:
    """Hash of (doc_id, index, normalized text) — survives re-chunking if the
    text in this position didn't change."""
    norm = re.sub(r"\s+", " ", text).strip()
    h = hashlib.sha1(f"{doc_id}|{chunk_index}|{norm}".encode("utf-8")).hexdigest()
    return f"{doc_id}_{chunk_index}_{h[:10]}"


def _split_into_paragraphs(text: str) -> list[str]:
    # Legal opinions are paragraph-structured; preserve those boundaries.
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_document(
    *,
    doc_id: str,
    text: str,
    title: str | None = None,
    court: str | None = None,
    date: str | None = None,
    url: str | None = None,
    target_words: int = 350,
    overlap_words: int = 50,
) -> list[Chunk]:
    """Greedy paragraph-aware chunker.

    Combines whole paragraphs until we hit `target_words`, then starts a new
    chunk with `overlap_words` of trailing context from the previous chunk.
    Paragraph-aware chunking matters for legal text because splitting mid-clause
    destroys the legal meaning.
    """
    paragraphs = _split_into_paragraphs(text)
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_words = 0
    idx = 0

    def flush() -> None:
        nonlocal buf, buf_words, idx
        if not buf:
            return
        chunk_text = "\n\n".join(buf).strip()
        chunks.append(Chunk(
            chunk_id=_stable_chunk_id(doc_id, idx, chunk_text),
            doc_id=doc_id,
            text=chunk_text,
            title=title,
            court=court,
            date=date,
            url=url,
            chunk_index=idx,
        ))
        idx += 1
        # Start next buffer with overlap from the tail of this chunk's words
        if overlap_words > 0:
            tail = chunk_text.split()[-overlap_words:]
            buf = [" ".join(tail)] if tail else []
            buf_words = len(tail)
        else:
            buf = []
            buf_words = 0

    for para in paragraphs:
        n = len(para.split())
        if buf_words + n > target_words and buf:
            flush()
        buf.append(para)
        buf_words += n

    flush()
    return chunks


def load_corpus_jsonl(path: Path) -> Iterator[Chunk]:
    """Load a JSONL of pre-chunked records (one Chunk per line)."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            yield Chunk(**obj)


def write_corpus_jsonl(path: Path, chunks: Iterable[Chunk]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_json(), ensure_ascii=False) + "\n")
            n += 1
    return n
