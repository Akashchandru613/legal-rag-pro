"""Run a single query through the full pipeline.

Usage:
  python scripts/run_query.py "What is the standard for qualified immunity?"
  python scripts/run_query.py --no-rerank --no-rewrite "..."
  python scripts/run_query.py --k 8 "..."
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalrag.config import CONFIG
from legalrag.pipeline import run
from legalrag.retrievers import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", help="Natural-language question.")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-rewrite", action="store_true")
    ap.add_argument("--no-answer", action="store_true")
    ap.add_argument("--no-faithfulness", action="store_true")
    ap.add_argument("--json", action="store_true", help="Emit the full log row as JSON.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    bm25 = BM25Retriever.load(CONFIG.indices_dir / "bm25.pkl")
    dense = DenseRetriever.load(CONFIG.indices_dir / "dense")
    retriever = HybridRetriever(bm25, dense, rrf_k=CONFIG.rrf_k, first_stage_k=30)
    if not args.no_rerank:
        retriever = CrossEncoderReranker(retriever, model_name=CONFIG.reranker_model, first_stage_k=30)

    result = run(
        args.query,
        retriever,
        k=args.k,
        rewrite=not args.no_rewrite,
        answer=not args.no_answer,
        check=not args.no_faithfulness,
    )

    if args.json:
        print(json.dumps(result.to_log_row(), indent=2, default=str))
        return 0

    # Human-readable summary
    print(f"\n=== Query ===\n{result.query}")
    if result.rewritten:
        print(f"\n=== Rewritten ===\n{result.rewritten.rewritten}")
        if result.rewritten.expansion_terms:
            print(f"Expansion: {', '.join(result.rewritten.expansion_terms)}")
        if result.rewritten.doctrine:
            print(f"Doctrine: {result.rewritten.doctrine}")
    print(f"\n=== Retrieved {len(result.retrieved)} chunks ===")
    for i, r in enumerate(result.retrieved, 1):
        print(f"  {i}. [{r.chunk.chunk_id}] score={r.score:.4f}")
        print(f"     {r.chunk.text[:160].replace(chr(10), ' ')}…")

    if result.answer:
        print(f"\n=== Answer ===\n{result.answer.text}")
        print(f"\nCited: {result.answer.cited_chunk_ids}")
    if result.faithfulness:
        f = result.faithfulness
        print(f"\n=== Faithfulness ===")
        print(f"  score: {f.score:.2f}  (supported={f.n_supported}, partial={f.n_partial}, unsupported={f.n_unsupported})")
        for v in f.hallucinated_claims:
            print(f"  ⚠ UNSUPPORTED: {v.claim}")
            print(f"     reason: {v.reason}")
    if result.warnings:
        print(f"\n=== Warnings ===")
        for w in result.warnings:
            print(f"  - {w}")
    print(f"\nLatency (ms): {result.latency_ms}")
    print(f"Logged as request_id={result.request_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
