"""End-to-end CLI: ask a legal question, get an answer with citations + faithfulness check.

Usage:
  python scripts/ask.py "What is the standard for qualified immunity?"
  python scripts/ask.py "..." --no-rewrite           # skip query rewriting
  python scripts/ask.py "..." --no-rerank            # skip cross-encoder
  python scripts/ask.py "..." --k 3                  # top-k results

Requires GROQ_API_KEY or GEMINI_API_KEY in env (both have free tiers).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalrag import pipeline
from legalrag.config import CONFIG
from legalrag.retrievers import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
)

log = logging.getLogger(__name__)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-rewrite", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-answer", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--json", action="store_true", help="Emit the full pipeline result as JSON")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    bm25 = BM25Retriever.load(CONFIG.indices_dir / "bm25.pkl")
    dense = DenseRetriever.load(CONFIG.indices_dir / "dense")
    base = HybridRetriever(bm25, dense, rrf_k=CONFIG.rrf_k, first_stage_k=CONFIG.top_k_first_stage)
    retriever = base if args.no_rerank else CrossEncoderReranker(
        base, model_name=CONFIG.reranker_model, first_stage_k=CONFIG.top_k_first_stage,
    )

    result = pipeline.run(
        args.query,
        retriever,
        k=args.k,
        rewrite=not args.no_rewrite,
        answer=not args.no_answer,
        check=not args.no_check,
    )

    if args.json:
        print(json.dumps(result.to_log_row(), indent=2, default=str))
        return 0

    print(f"\n=== Query ===\n{result.query}")
    if result.rewritten and result.rewritten.rewritten != result.query:
        print(f"\n=== Rewritten ===\n{result.rewritten.rewritten}")
        if result.rewritten.expansion_terms:
            print(f"Expansion: {', '.join(result.rewritten.expansion_terms)}")
        if result.rewritten.doctrine:
            print(f"Doctrine:  {result.rewritten.doctrine}")

    print(f"\n=== Retrieved (top {len(result.retrieved)}) ===")
    for i, r in enumerate(result.retrieved, 1):
        print(f"  {i}. [{r.chunk.chunk_id}] score={r.score:.4f}")
        snippet = r.chunk.text[:200].replace("\n", " ")
        print(f"     {snippet}…")

    if result.answer:
        print(f"\n=== Answer ===\n{result.answer.text}")
        print(f"\nCited: {result.answer.cited_chunk_ids or '(no citations parsed)'}")

    if result.faithfulness:
        f = result.faithfulness
        print(f"\n=== Faithfulness ===")
        print(f"  Score: {f.score:.2f}  ({f.n_supported} supported / {f.n_partial} partial / {f.n_unsupported} unsupported, n={f.n_claims})")
        if f.hallucinated_claims:
            print("  Flagged claims:")
            for v in f.hallucinated_claims:
                print(f"    - {v.claim}")
                if v.reason:
                    print(f"      reason: {v.reason}")

    print(f"\n=== Latency ===")
    for name, ms in result.latency_ms.items():
        print(f"  {name}: {ms:.0f} ms")

    if result.warnings:
        print(f"\n=== Warnings ===")
        for w in result.warnings:
            print(f"  - {w}")

    print(f"\nLogged as request {result.request_id} to {CONFIG.request_log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
