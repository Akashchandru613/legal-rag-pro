"""End-to-end RAG pipeline.

  query
    → query rewriter (LLM)         ────────┐
    → hybrid retriever (BM25 + dense)      │
    → cross-encoder rerank                 │
    → answer generation (LLM)              ├──→ structured log row
    → faithfulness check (LLM)             │
  return AnswerWithGuardrails  ────────────┘

The pipeline takes a pre-built retriever (so the same instance can be reused
across many requests without reloading models) and the LLM hooks are gated on
API-key availability — if no key is set, we still return the retrieval results
so the system degrades gracefully.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, asdict, field
from typing import Optional, Sequence

from .answer import Answer, generate_answer
from .config import CONFIG
from .guardrails.faithfulness import FaithfulnessReport, check_faithfulness
from .guardrails.query_rewriter import RewrittenQuery, rewrite_query
from .llm import NoLLMConfiguredError
from .logging_ import log_request, new_request_id
from .retrievers.base import Retriever, RetrievalResult

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    request_id: str
    query: str
    rewritten: Optional[RewrittenQuery]
    retrieved: list[RetrievalResult]
    answer: Optional[Answer]
    faithfulness: Optional[FaithfulnessReport]
    latency_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_log_row(self) -> dict:
        return {
            "request_id": self.request_id,
            "query": self.query,
            "rewritten_query": self.rewritten.rewritten if self.rewritten else None,
            "expansion_terms": self.rewritten.expansion_terms if self.rewritten else [],
            "doctrine": self.rewritten.doctrine if self.rewritten else None,
            "retrieved": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "doc_id": r.chunk.doc_id,
                    "score": r.score,
                    "components": r.components,
                }
                for r in self.retrieved
            ],
            "answer_text": self.answer.text if self.answer else None,
            "cited_chunk_ids": self.answer.cited_chunk_ids if self.answer else [],
            "faithfulness": self.faithfulness.to_json() if self.faithfulness else None,
            "latency_ms": self.latency_ms,
            "warnings": self.warnings,
        }


def run(
    query: str,
    retriever: Retriever,
    *,
    k: int = 5,
    rewrite: bool = True,
    answer: bool = True,
    check: bool = True,
) -> PipelineResult:
    """Run the full pipeline. Each LLM-dependent stage is opt-out so you can run
    retrieval-only smoke tests without an API key."""
    rid = new_request_id()
    latencies: dict[str, float] = {}
    warnings: list[str] = []

    # 1. Query rewriting
    rewritten: Optional[RewrittenQuery] = None
    if rewrite:
        t0 = time.perf_counter()
        try:
            rewritten = rewrite_query(query)
        except NoLLMConfiguredError as e:
            warnings.append(f"query_rewrite_skipped: {e}")
        latencies["query_rewrite_ms"] = (time.perf_counter() - t0) * 1000

    retrieval_query = rewritten.rewritten if rewritten and rewritten.rewritten else query

    # 2. Retrieval (hybrid+rerank if the retriever you passed is configured that way)
    t0 = time.perf_counter()
    retrieved: list[RetrievalResult] = list(retriever.search(retrieval_query, k))
    latencies["retrieval_ms"] = (time.perf_counter() - t0) * 1000

    # 3. Answer generation
    ans: Optional[Answer] = None
    if answer:
        t0 = time.perf_counter()
        try:
            ans = generate_answer(query, retrieved)
        except NoLLMConfiguredError as e:
            warnings.append(f"answer_skipped: {e}")
        latencies["answer_ms"] = (time.perf_counter() - t0) * 1000

    # 4. Faithfulness check
    faith: Optional[FaithfulnessReport] = None
    if check and ans and retrieved:
        t0 = time.perf_counter()
        try:
            faith = check_faithfulness(ans.text, retrieved)
        except NoLLMConfiguredError as e:
            warnings.append(f"faithfulness_skipped: {e}")
        latencies["faithfulness_ms"] = (time.perf_counter() - t0) * 1000

    result = PipelineResult(
        request_id=rid,
        query=query,
        rewritten=rewritten,
        retrieved=retrieved,
        answer=ans,
        faithfulness=faith,
        latency_ms=latencies,
        warnings=warnings,
    )

    # 5. Log (best-effort; never blocks the response)
    try:
        log_request(result.to_log_row())
    except Exception as e:
        log.warning("Request logging failed: %s", e)

    return result
