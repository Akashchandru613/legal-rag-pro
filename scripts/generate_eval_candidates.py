"""Generate candidate (query, chunk) pairs for human labeling.

Strategy: for each query, pull top-K from BM25 AND top-K from dense. Union them.
This gives the labeler a mix of lexical and semantic hits — important so the
final judgments aren't biased toward whatever retriever happened to seed them.

The labeler then labels each candidate 0/1/2. We do NOT auto-label — the whole
point of the eval set is that the labels are yours.

Usage:
  python scripts/generate_eval_candidates.py --per-retriever-k 10
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalrag.config import CONFIG
from legalrag.retrievers import BM25Retriever, DenseRetriever

log = logging.getLogger(__name__)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-retriever-k", type=int, default=10,
                    help="Top-K from each of BM25 and dense — union becomes the candidate set per query.")
    ap.add_argument("--queries", default=str(CONFIG.eval_dir / "queries.jsonl"))
    ap.add_argument("--out-dir", default=str(CONFIG.eval_dir / "candidates"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    queries_path = Path(args.queries)
    if not queries_path.exists():
        log.error("No queries at %s — seed it first (one {query_id, query} per line).", queries_path)
        return 1

    bm25 = BM25Retriever.load(CONFIG.indices_dir / "bm25.pkl")
    dense = DenseRetriever.load(CONFIG.indices_dir / "dense")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(queries_path) as f:
        queries = [json.loads(line) for line in f if line.strip()]

    total_pairs = 0
    for q in queries:
        qid, query = q["query_id"], q["query"]
        bm = list(bm25.search(query, args.per_retriever_k))
        de = list(dense.search(query, args.per_retriever_k))
        # Tag sources, dedupe by chunk_id
        seen: dict[str, dict] = {}
        for hit in bm:
            seen[hit.chunk.chunk_id] = {"hit": hit, "source": "bm25"}
        for hit in de:
            if hit.chunk.chunk_id in seen:
                seen[hit.chunk.chunk_id]["source"] = "both"
            else:
                seen[hit.chunk.chunk_id] = {"hit": hit, "source": "dense"}

        out_path = out_dir / f"{qid}.jsonl"
        with open(out_path, "w") as f:
            for cid, rec in seen.items():
                c = rec["hit"].chunk
                f.write(json.dumps({
                    "query_id": qid,
                    "chunk_id": cid,
                    "text": c.text,
                    "title": c.title,
                    "court": c.court,
                    "date": c.date,
                    "source": rec["source"],
                }, ensure_ascii=False) + "\n")
                total_pairs += 1

    log.info("Wrote %d candidate pairs across %d queries -> %s", total_pairs, len(queries), out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
