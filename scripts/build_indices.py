"""Build BM25 and dense indices from a corpus JSONL.

Usage:
  python scripts/build_indices.py --corpus data/corpus/courtlistener.jsonl
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalrag.config import CONFIG
from legalrag.data import load_corpus_jsonl
from legalrag.retrievers import BM25Retriever, DenseRetriever

log = logging.getLogger(__name__)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CONFIG.corpus_dir / "courtlistener.jsonl"))
    ap.add_argument("--indices-dir", default=str(CONFIG.indices_dir))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        log.error("Corpus not found: %s — run scripts/download_courtlistener.py first.", corpus_path)
        return 1

    chunks = list(load_corpus_jsonl(corpus_path))
    log.info("Loaded %d chunks", len(chunks))

    indices_dir = Path(args.indices_dir)

    log.info("Building BM25 …")
    bm25 = BM25Retriever(chunks)
    bm25.save(indices_dir / "bm25.pkl")

    log.info("Building dense (%s) …", CONFIG.embedding_model)
    dense = DenseRetriever.build(chunks, CONFIG.embedding_model)
    dense.save(indices_dir / "dense")

    log.info("Done. Indices written under %s", indices_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
