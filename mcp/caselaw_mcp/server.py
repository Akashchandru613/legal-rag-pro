"""MCP server exposing legal-rag-pro retrieval over the Model Context Protocol.

Transports: STDIO (default, works with Claude Desktop / Claude Code / Cursor) and
optionally SSE for remote use. Run with:

  caselaw-mcp                   # STDIO (the usual case)
  caselaw-mcp --transport sse   # HTTP/SSE on :8765

Design notes:
  - Retrievers/models load LAZILY on the first tool call, then are cached. This
    keeps `mcp` startup fast (cold STDIO handshake = ~50ms) and only pays the
    ~10s model-load cost when a tool actually fires.
  - Tools return structured dicts, not free-form text — the MCP client (Claude)
    sees real fields it can compose with other tools.
  - One resource (`caselaw://chunk/{id}`) lets Claude follow citations from an
    answer back to the underlying chunk without another tool call.
  - One prompt template (`legal_research`) gives the client a known-good system
    prompt for using the tools effectively.
"""
from __future__ import annotations

import functools
import json
import logging
from typing import Any

from mcp.server.fastmcp import FastMCP

# These imports come from the parent `legalrag` package — installed editable from ../
from legalrag import pipeline
from legalrag.config import CONFIG
from legalrag.data import load_corpus_jsonl
from legalrag.guardrails.query_rewriter import rewrite_query
from legalrag.retrievers import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
)

log = logging.getLogger(__name__)

mcp = FastMCP(
    "caselaw-mcp",
    instructions=(
        "Tools for searching U.S. case law via a production legal RAG system "
        "(hybrid BM25 + dense retrieval + cross-encoder rerank). "
        "Use `search_caselaw` for raw passages, `ask_caselaw` for a cited answer "
        "with faithfulness verification, `rewrite_legal_query` to convert lay "
        "language into doctrinal vocabulary."
    ),
)


# ---------------------------------------------------------------------------
# Lazy retriever singletons. We don't load 500MB of model weights until a tool
# is actually called; this keeps `mcp` server startup snappy.
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _retriever_with_rerank():
    log.info("Loading BM25 + dense + reranker (one-time cost)…")
    bm25 = BM25Retriever.load(CONFIG.indices_dir / "bm25.pkl")
    dense = DenseRetriever.load(CONFIG.indices_dir / "dense")
    base = HybridRetriever(bm25, dense, rrf_k=CONFIG.rrf_k, first_stage_k=CONFIG.top_k_first_stage)
    return CrossEncoderReranker(
        base, model_name=CONFIG.reranker_model, first_stage_k=CONFIG.top_k_first_stage,
    )


@functools.lru_cache(maxsize=1)
def _retriever_no_rerank():
    bm25 = BM25Retriever.load(CONFIG.indices_dir / "bm25.pkl")
    dense = DenseRetriever.load(CONFIG.indices_dir / "dense")
    return HybridRetriever(bm25, dense, rrf_k=CONFIG.rrf_k, first_stage_k=CONFIG.top_k_first_stage)


@functools.lru_cache(maxsize=1)
def _chunk_index() -> dict:
    """Build an in-memory chunk_id → Chunk map for the resource handler."""
    # Pull straight from the bm25 retriever's chunks (already loaded)
    retriever = _retriever_no_rerank()
    chunks = retriever.bm25.chunks  # type: ignore[attr-defined]
    return {c.chunk_id: c for c in chunks}


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@mcp.tool()
def search_caselaw(query: str, k: int = 5, rerank: bool = True) -> list[dict[str, Any]]:
    """Search U.S. case law and return the top-k most relevant passages.

    Uses hybrid retrieval: BM25 (lexical) + dense embeddings (semantic) fused
    via Reciprocal Rank Fusion, then optionally re-scored by a cross-encoder.

    Args:
        query: The search query. Plain English works; doctrinal terms work better.
        k: Number of passages to return (default 5, max 20).
        rerank: Whether to apply cross-encoder reranking (default True; ~200ms slower but materially more accurate).
    """
    k = max(1, min(k, 20))
    retriever = _retriever_with_rerank() if rerank else _retriever_no_rerank()
    hits = list(retriever.search(query, k))
    return [
        {
            "chunk_id": h.chunk.chunk_id,
            "doc_id": h.chunk.doc_id,
            "score": round(float(h.score), 4),
            "title": h.chunk.title,
            "court": h.chunk.court,
            "date": h.chunk.date,
            "url": h.chunk.url,
            "text": h.chunk.text,
            "components": {k_: round(float(v), 4) for k_, v in (h.components or {}).items()},
        }
        for h in hits
    ]


@mcp.tool()
def ask_caselaw(question: str, k: int = 5, check_faithfulness: bool = True) -> dict[str, Any]:
    """Answer a legal question using the case-law corpus, with inline citations and a faithfulness audit.

    Runs the full RAG pipeline: query rewriting → hybrid retrieval + rerank →
    answer generation with mandatory `[chunk_id]` citations → per-claim
    faithfulness check that flags any claim not supported by the cited sources.

    Requires GROQ_API_KEY or GEMINI_API_KEY to be set in the server's environment.

    Args:
        question: The legal question to answer.
        k: Number of passages to ground the answer in (default 5).
        check_faithfulness: Whether to run the per-claim verification pass (default True).
    """
    k = max(1, min(k, 20))
    retriever = _retriever_with_rerank()
    result = pipeline.run(
        question,
        retriever,
        k=k,
        rewrite=True,
        answer=True,
        check=check_faithfulness,
    )

    return {
        "request_id": result.request_id,
        "question": result.query,
        "rewritten_query": result.rewritten.rewritten if result.rewritten else None,
        "doctrine": result.rewritten.doctrine if result.rewritten else None,
        "answer": result.answer.text if result.answer else None,
        "cited_chunk_ids": result.answer.cited_chunk_ids if result.answer else [],
        "retrieved_chunk_ids": [r.chunk.chunk_id for r in result.retrieved],
        "faithfulness": (
            {
                "score": round(result.faithfulness.score, 3),
                "n_claims": result.faithfulness.n_claims,
                "n_supported": result.faithfulness.n_supported,
                "n_partial": result.faithfulness.n_partial,
                "n_unsupported": result.faithfulness.n_unsupported,
                "flagged": [v.to_json() for v in result.faithfulness.hallucinated_claims],
            }
            if result.faithfulness
            else None
        ),
        "latency_ms": result.latency_ms,
        "warnings": result.warnings,
    }


@mcp.tool()
def rewrite_legal_query(query: str) -> dict[str, Any]:
    """Rewrite a lay-language legal question into doctrinal vocabulary + BM25 expansion terms.

    Useful for chaining: rewrite a vague user query first, then feed the result
    into `search_caselaw` for higher recall.

    Requires GROQ_API_KEY or GEMINI_API_KEY.

    Args:
        query: The original (possibly lay-language) legal question.
    """
    rw = rewrite_query(query)
    return {
        "original": rw.original,
        "rewritten": rw.rewritten,
        "expansion_terms": rw.expansion_terms,
        "doctrine": rw.doctrine,
    }


# ---------------------------------------------------------------------------
# Resource — fetch one chunk by id (e.g. to follow a citation from an answer).
# ---------------------------------------------------------------------------
@mcp.resource("caselaw://chunk/{chunk_id}")
def get_chunk(chunk_id: str) -> str:
    """Return the full text + metadata of a specific chunk by its stable id.

    Use this after `ask_caselaw` to inspect the actual passage behind a citation.
    """
    idx = _chunk_index()
    chunk = idx.get(chunk_id)
    if chunk is None:
        return json.dumps({"error": "not_found", "chunk_id": chunk_id})
    return json.dumps(chunk.to_json(), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Prompt template — gives clients a known-good system prompt for using these tools.
# ---------------------------------------------------------------------------
@mcp.prompt()
def legal_research(question: str) -> str:
    """A system prompt that gets the most out of the caselaw tools."""
    return (
        "You are a legal research assistant with access to a U.S. case-law search system.\n\n"
        "For this question, follow this workflow:\n"
        "  1. Call `rewrite_legal_query` to convert the question into doctrinal terms (skip if already doctrinal).\n"
        "  2. Call `ask_caselaw` with the rewritten question.\n"
        "  3. If the faithfulness score is below 0.8 OR any claim is flagged, re-run with k=10 OR use `search_caselaw` and synthesize the answer yourself.\n"
        "  4. Always preserve the inline `[chunk_id]` citations from the underlying tool.\n"
        "  5. If you need the full text behind a citation, fetch the resource `caselaw://chunk/<chunk_id>`.\n\n"
        f"Question: {question}"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run() -> None:
    """Console-script entry point — defaults to STDIO transport."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    if args.transport == "sse":
        mcp.run(transport="sse")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    run()
