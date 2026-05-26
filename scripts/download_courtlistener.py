"""Download a sample of opinions from CourtListener's free API.

CourtListener (https://www.courtlistener.com/help/api/rest/) gives unauthenticated
access at ~5000 reqs/hr. Set COURTLISTENER_TOKEN for higher limits.

Usage:
  python scripts/download_courtlistener.py --n 200 --court scotus
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalrag.config import CONFIG
from legalrag.data import chunk_document, write_corpus_jsonl

log = logging.getLogger(__name__)

API = "https://www.courtlistener.com/api/rest/v4/opinions/"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="Number of opinions to download")
    ap.add_argument("--court", default="scotus", help="CourtListener court slug (e.g. scotus, ca9)")
    ap.add_argument("--out", default=str(CONFIG.corpus_dir / "courtlistener.jsonl"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    headers = {}
    if CONFIG.courtlistener_token:
        headers["Authorization"] = f"Token {CONFIG.courtlistener_token}"
    else:
        log.error(
            "CourtListener now requires authentication. Free tokens at "
            "https://www.courtlistener.com/help/api/rest/#authentication — "
            "then set COURTLISTENER_TOKEN=<token> and re-run. "
            "Or use scripts/download_huggingface.py for a no-auth alternative."
        )
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    collected: list = []
    url: str | None = f"{API}?court={args.court}&order_by=-date_created"
    while url and len(collected) < args.n:
        log.info("Fetching %s (have %d/%d)", url, len(collected), args.n)
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        page = resp.json()
        for op in page.get("results", []):
            text = op.get("plain_text") or op.get("html_lawbox") or op.get("html") or ""
            # Strip very crude HTML if present — fine for a sample corpus.
            text = text.replace("<br>", "\n").replace("</p>", "\n")
            text = "".join(c for c in text if c == "\n" or c == "\t" or ord(c) >= 32)
            if not text.strip():
                continue
            doc_id = f"cl-{op['id']}"
            chunks = chunk_document(
                doc_id=doc_id,
                text=text,
                title=op.get("type"),
                court=args.court,
                date=op.get("date_created"),
                url=op.get("absolute_url"),
            )
            collected.extend(chunks)
            if len(collected) >= args.n * 8:  # roughly 8 chunks per opinion ceiling
                break
        url = page.get("next")
        time.sleep(0.5)  # be polite

    n = write_corpus_jsonl(out_path, collected)
    log.info("Wrote %d chunks to %s", n, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
