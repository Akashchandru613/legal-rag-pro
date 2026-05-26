"""Run the 4-config ablation and emit the resume table.

Configs:
  - bm25         BM25 only
  - dense        dense (MiniLM) only
  - hybrid       RRF(BM25, dense)
  - hybrid+rerank  RRF top-K → cross-encoder rerank

Usage:
  python scripts/run_ablation.py --k 10
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalrag.config import CONFIG
from legalrag.eval import AblationConfig, run_ablation, summarize
from legalrag.eval.harness import load_judgments
from legalrag.retrievers import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
)

log = logging.getLogger(__name__)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out-dir", default=str(CONFIG.eval_dir / "results"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    eval_queries = load_judgments(
        CONFIG.eval_dir / "queries.jsonl",
        CONFIG.eval_dir / "judgments.jsonl",
    )
    if not eval_queries:
        log.error("No labeled queries found. Run the labeler to produce judgments.jsonl first.")
        return 1
    log.info("Loaded %d labeled queries", len(eval_queries))

    # Build retrievers lazily (each AblationConfig.build is only called when its
    # row is evaluated) — keeps peak memory predictable on small machines.
    bm25_path = CONFIG.indices_dir / "bm25.pkl"
    dense_path = CONFIG.indices_dir / "dense"

    configs = [
        AblationConfig("bm25",          lambda: BM25Retriever.load(bm25_path)),
        AblationConfig("dense",         lambda: DenseRetriever.load(dense_path)),
        AblationConfig("hybrid",        lambda: HybridRetriever(
            BM25Retriever.load(bm25_path),
            DenseRetriever.load(dense_path),
            rrf_k=CONFIG.rrf_k,
            first_stage_k=CONFIG.top_k_first_stage,
        )),
        AblationConfig("hybrid+rerank", lambda: CrossEncoderReranker(
            HybridRetriever(
                BM25Retriever.load(bm25_path),
                DenseRetriever.load(dense_path),
                rrf_k=CONFIG.rrf_k,
                first_stage_k=CONFIG.top_k_first_stage,
            ),
            model_name=CONFIG.reranker_model,
            first_stage_k=CONFIG.top_k_first_stage,
        )),
    ]

    results = run_ablation(configs, eval_queries, k=args.k, out_dir=Path(args.out_dir))
    print("\n" + summarize(results, k=args.k))
    return 0


if __name__ == "__main__":
    sys.exit(main())
