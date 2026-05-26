"""No-auth alternative corpus downloader.

Uses HuggingFace `datasets` to pull legal case text. Default source is `lex_glue`'s
SCOTUS subset (Supreme Court opinions, freely downloadable, no token).

Usage:
  python scripts/download_huggingface.py --n 100
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalrag.config import CONFIG
from legalrag.data import chunk_document, write_corpus_jsonl

log = logging.getLogger(__name__)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="Number of opinions to chunk")
    ap.add_argument("--dataset", default="lex_glue", help="HF dataset name")
    ap.add_argument("--subset", default="scotus", help="HF dataset config")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=str(CONFIG.corpus_dir / "huggingface.jsonl"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        from datasets import load_dataset
    except ImportError:
        log.error("Run: pip install datasets")
        return 1

    log.info("Loading %s/%s [%s] from HuggingFace …", args.dataset, args.subset, args.split)
    ds = load_dataset(args.dataset, args.subset, split=args.split)

    chunks: list = []
    for i, row in enumerate(ds):
        if i >= args.n:
            break
        # lex_glue/scotus rows have a "text" field. Be resilient to other schemas.
        text = row.get("text") or row.get("opinion_text") or row.get("body") or ""
        if not text or not text.strip():
            continue
        doc_id = f"hf-{args.subset}-{i}"
        chunks.extend(chunk_document(
            doc_id=doc_id,
            text=text,
            title=str(row.get("label", row.get("title", "")))[:120] or None,
            court=args.subset,
            date=None,
            url=None,
        ))

    n = write_corpus_jsonl(Path(args.out), chunks)
    log.info("Wrote %d chunks from %d opinions -> %s", n, min(args.n, len(ds)), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
