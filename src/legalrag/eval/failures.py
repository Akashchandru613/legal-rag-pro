"""Failure-mode analysis.

After running the ablation, this module:
  1. Identifies queries where the best system (hybrid+rerank) still gets it wrong
     — defined as MRR@10 = 0 OR no relevant chunk in top-3.
  2. Categorizes each failure into one of a fixed taxonomy below.
  3. Emits a markdown report with the worst N queries, their retrieved top-3,
     the gold-relevant chunks they missed, and a hypothesis tag.

The taxonomy is what differentiates this from a feature list — the README spec
says "nobody writes failure analyses; everyone writes feature lists". The tags
are designed to surface ACTIONABLE failure classes (corpus-gap, embedding-blind-spot,
lexical-mismatch, etc.) rather than vague "model was wrong".
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Sequence

from ..data import Chunk, load_corpus_jsonl
from .harness import EvalQuery, load_judgments
from .metrics import mrr_at_k, recall_at_k

log = logging.getLogger(__name__)


# Ordered: when more than one tag applies, the first matching wins.
FAILURE_TAGS = [
    "corpus-gap",             # no relevant chunk EXISTS in the corpus
    "lexical-mismatch",       # query uses lay terms; corpus uses doctrine names
    "doctrine-mismatch",      # both terms differ but RELATED — semantic gap
    "embedding-blind-spot",   # BM25 found relevant chunk but dense missed it
    "lexical-blind-spot",     # dense found relevant chunk but BM25 missed it
    "rerank-regression",      # hybrid had it in top-K, rerank pushed it down
    "ambiguous-query",        # query has multiple valid interpretations
    "near-miss-chunk-boundary",  # relevant content split across chunks; neither chunk fully relevant
    "other",
]


@dataclass
class FailureCase:
    query_id: str
    query: str
    best_system_top3: list[str]            # chunk ids returned by hybrid+rerank
    gold_relevant_chunk_ids: list[str]     # all chunks with grade > 0 in judgments
    diagnostic: dict                       # per-retriever ranks of the gold chunks
    tag: str
    hypothesis: str = ""
    notes: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def _per_retriever_rank(retrieved_ranking: Sequence[str], chunk_id: str) -> int | None:
    """1-based rank, or None if absent."""
    try:
        return list(retrieved_ranking).index(chunk_id) + 1
    except ValueError:
        return None


def categorize_failure(
    *,
    query: EvalQuery,
    rankings: dict[str, list[str]],    # config_name -> ranked chunk_ids
    chunks_by_id: dict[str, Chunk],
    gold_ids: list[str],
) -> tuple[str, str]:
    """Heuristic categorization. Returns (tag, one-line hypothesis)."""
    if not gold_ids:
        return "corpus-gap", "No labeled-relevant chunk exists in the corpus for this query."

    bm25_rank = min((r for cid in gold_ids if (r := _per_retriever_rank(rankings.get("bm25", []), cid))), default=None)
    dense_rank = min((r for cid in gold_ids if (r := _per_retriever_rank(rankings.get("dense", []), cid))), default=None)
    hybrid_rank = min((r for cid in gold_ids if (r := _per_retriever_rank(rankings.get("hybrid", []), cid))), default=None)
    rerank_rank = min((r for cid in gold_ids if (r := _per_retriever_rank(rankings.get("hybrid+rerank", []), cid))), default=None)

    # Rerank pushed a gold chunk DOWN from where hybrid had it.
    if hybrid_rank is not None and hybrid_rank <= 5 and (rerank_rank is None or rerank_rank > hybrid_rank + 3):
        return "rerank-regression", (
            f"hybrid had gold @ rank {hybrid_rank}; rerank dropped it to "
            f"{rerank_rank if rerank_rank is not None else 'out-of-top-K'}."
        )

    # Dense found it, BM25 didn't.
    if dense_rank is not None and dense_rank <= 10 and (bm25_rank is None or bm25_rank > 30):
        return "lexical-mismatch", "Dense embedder found the gold chunk; BM25 missed (lay-vs-doctrine vocabulary mismatch)."

    # BM25 found it, dense didn't.
    if bm25_rank is not None and bm25_rank <= 10 and (dense_rank is None or dense_rank > 30):
        return "embedding-blind-spot", "BM25 found the gold chunk; dense missed (likely numeric / cite / proper-noun)."

    # Neither found it.
    if (bm25_rank is None or bm25_rank > 30) and (dense_rank is None or dense_rank > 30):
        return "doctrine-mismatch", "Neither retriever ranked the gold chunk in top-30 — semantic gap between query and corpus phrasing."

    return "other", "Both retrievers had partial signal; further investigation needed."


def build_failure_report(
    *,
    eval_queries: list[EvalQuery],
    rankings_per_config: dict[str, dict[str, list[str]]],  # config -> query_id -> ranking
    chunks_by_id: dict[str, Chunk],
    primary_config: str = "hybrid+rerank",
    top_n: int = 20,
    k_for_failure: int = 3,
) -> list[FailureCase]:
    failures: list[FailureCase] = []
    primary_rankings = rankings_per_config.get(primary_config, {})

    for eq in eval_queries:
        ranking = primary_rankings.get(eq.query_id, [])
        recall_top_k = recall_at_k(ranking, eq.judgments, k_for_failure)
        mrr = mrr_at_k(ranking, eq.judgments, 10)
        if recall_top_k > 0 and mrr > 0.5:
            continue  # passes — not a failure

        gold_ids = [cid for cid, grade in eq.judgments.items() if grade > 0]
        rankings_for_query = {cfg: r.get(eq.query_id, []) for cfg, r in rankings_per_config.items()}

        # Diagnostic: where did each retriever rank the gold chunks?
        diag = {}
        for cfg_name, ranks in rankings_for_query.items():
            diag[cfg_name] = {gid: _per_retriever_rank(ranks, gid) for gid in gold_ids}

        tag, hypothesis = categorize_failure(
            query=eq, rankings=rankings_for_query, chunks_by_id=chunks_by_id, gold_ids=gold_ids,
        )
        failures.append(FailureCase(
            query_id=eq.query_id,
            query=eq.query,
            best_system_top3=ranking[:3],
            gold_relevant_chunk_ids=gold_ids,
            diagnostic=diag,
            tag=tag,
            hypothesis=hypothesis,
        ))

    failures.sort(key=lambda f: (f.tag, f.query_id))
    return failures[:top_n]


def render_failure_markdown(failures: list[FailureCase], chunks_by_id: dict[str, Chunk]) -> str:
    if not failures:
        return "_No failures detected at the configured threshold._\n"

    # Group by tag
    by_tag: dict[str, list[FailureCase]] = {}
    for f in failures:
        by_tag.setdefault(f.tag, []).append(f)

    out = ["# Failure-mode analysis\n"]
    out.append(f"_{len(failures)} failures across {len(by_tag)} categories._\n")
    out.append("\n## Distribution\n")
    out.append("| Tag | Count |")
    out.append("|---|---|")
    for tag in FAILURE_TAGS:
        if tag in by_tag:
            out.append(f"| `{tag}` | {len(by_tag[tag])} |")
    out.append("")

    for tag in FAILURE_TAGS:
        if tag not in by_tag:
            continue
        out.append(f"\n## `{tag}` ({len(by_tag[tag])})\n")
        for f in by_tag[tag]:
            out.append(f"### {f.query_id}: {f.query}\n")
            out.append(f"**Hypothesis:** {f.hypothesis}\n")
            out.append(f"**Gold-relevant chunks:** `{f.gold_relevant_chunk_ids}`")
            out.append(f"**Top-3 from primary system:** `{f.best_system_top3}`")
            out.append(f"\n**Where each retriever ranked the gold chunks:**\n")
            out.append("| Config | " + " | ".join(f.gold_relevant_chunk_ids) + " |")
            out.append("|" + "---|" * (len(f.gold_relevant_chunk_ids) + 1))
            for cfg, ranks in f.diagnostic.items():
                cells = [str(ranks.get(g) or "—") for g in f.gold_relevant_chunk_ids]
                out.append(f"| {cfg} | " + " | ".join(cells) + " |")
            out.append("")
    return "\n".join(out) + "\n"
