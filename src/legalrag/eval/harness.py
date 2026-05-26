"""Ablation harness.

Takes a set of {query, judgments[chunk_id -> grade]} tuples plus a dict of
retrievers, runs each one over every query, and emits per-query and aggregate
metrics. Output is a markdown table you can paste into a README.
"""
from __future__ import annotations

import json
import logging
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .metrics import mrr_at_k, ndcg_at_k, recall_at_k
from ..retrievers.base import Retriever

log = logging.getLogger(__name__)


@dataclass
class EvalQuery:
    query_id: str
    query: str
    judgments: dict[str, int]   # chunk_id -> grade


@dataclass
class AblationConfig:
    name: str                       # column header in the results table
    build: Callable[[], Retriever]  # deferred construction so we don't load all models at once


def load_judgments(queries_path: Path, judgments_path: Path) -> list[EvalQuery]:
    """Load queries + relevance judgments from JSONL files.

    queries.jsonl rows:    {"query_id": "...", "query": "..."}
    judgments.jsonl rows:  {"query_id": "...", "chunk_id": "...", "grade": 0|1|2}
    """
    queries = {}
    with open(queries_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            queries[row["query_id"]] = row["query"]

    by_qid: dict[str, dict[str, int]] = {qid: {} for qid in queries}
    with open(judgments_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = row["query_id"]
            if qid not in by_qid:
                continue
            by_qid[qid][row["chunk_id"]] = int(row["grade"])

    return [
        EvalQuery(query_id=qid, query=q, judgments=by_qid.get(qid, {}))
        for qid, q in queries.items()
        if by_qid.get(qid)  # skip unlabeled queries
    ]


def evaluate(
    retriever: Retriever,
    eval_queries: list[EvalQuery],
    *,
    k: int = 10,
) -> dict:
    """Run `retriever` over every eval query, compute metrics, return summary."""
    per_query = []
    for eq in eval_queries:
        t0 = time.perf_counter()
        hits = retriever.search(eq.query, k)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        ranked = [h.chunk.chunk_id for h in hits]
        per_query.append({
            "query_id": eq.query_id,
            "mrr": mrr_at_k(ranked, eq.judgments, k),
            "ndcg": ndcg_at_k(ranked, eq.judgments, k),
            "recall": recall_at_k(ranked, eq.judgments, k),
            "latency_ms": elapsed_ms,
            "ranked": ranked,
        })

    def avg(field: str) -> float:
        vals = [r[field] for r in per_query]
        return statistics.fmean(vals) if vals else 0.0

    return {
        "k": k,
        "n_queries": len(per_query),
        "mrr@k": avg("mrr"),
        "ndcg@k": avg("ndcg"),
        "recall@k": avg("recall"),
        "p50_latency_ms": statistics.median([r["latency_ms"] for r in per_query]) if per_query else 0,
        "p95_latency_ms": (
            statistics.quantiles([r["latency_ms"] for r in per_query], n=20)[-1]
            if len(per_query) >= 20 else max((r["latency_ms"] for r in per_query), default=0)
        ),
        "per_query": per_query,
    }


def run_ablation(
    configs: Iterable[AblationConfig],
    eval_queries: list[EvalQuery],
    *,
    k: int = 10,
    out_dir: Path | None = None,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for cfg in configs:
        log.info("Evaluating %s …", cfg.name)
        retriever = cfg.build()
        results[cfg.name] = evaluate(retriever, eval_queries, k=k)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)
        with open(out_dir / "results.md", "w") as f:
            f.write(summarize(results, k=k))

    return results


def summarize(results: dict[str, dict], *, k: int = 10) -> str:
    """Render a markdown table — paste into README or resume bullet."""
    cols = [
        ("Config",        lambda name, r: name),
        (f"MRR@{k}",      lambda name, r: f"{r['mrr@k']:.4f}"),
        (f"NDCG@{k}",     lambda name, r: f"{r['ndcg@k']:.4f}"),
        (f"Recall@{k}",   lambda name, r: f"{r['recall@k']:.4f}"),
        ("p50 ms",        lambda name, r: f"{r['p50_latency_ms']:.0f}"),
        ("p95 ms",        lambda name, r: f"{r['p95_latency_ms']:.0f}"),
        ("N",             lambda name, r: str(r["n_queries"])),
    ]
    header = "| " + " | ".join(c[0] for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(fn(name, r) for _, fn in cols) + " |"
        for name, r in results.items()
    ]
    return "\n".join([header, sep, *rows]) + "\n"
