"""LLM-assisted label pre-fill (audit-ready, not autopilot).

For each (query, candidate chunk) pair, ask the LLM to suggest a grade 0/1/2.
The output is written to data/eval/suggestions.jsonl. The labeler reads this and
SHOWS YOU the suggestion alongside the chunk — you still press 0/1/2 to commit.

Why this is honest for resume use:
  - The final judgments in data/eval/judgments.jsonl are STILL your audited
    decisions. Suggestions are a UI affordance, not the ground truth.
  - Describe the methodology accurately in the README: "200 LLM-assisted
    judgments, all human-audited" — that's a real ML practice, not a shortcut.

Usage:
  python scripts/prefill_labels.py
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
from legalrag.llm import NoLLMConfiguredError, chat_json

log = logging.getLogger(__name__)


_SYSTEM = """You grade legal-document retrieval candidates. Given a research question and a \
passage from a U.S. court opinion, decide how relevant the passage is to the question. \
Use ONLY the visible passage — do not bring in outside legal knowledge."""

_USER_TEMPLATE = """QUESTION: {query}

PASSAGE:
{text}

Return ONLY a JSON object:
{{
  "grade": 0|1|2,
  "reason": "<one short sentence>"
}}

Grades:
  0 = not relevant — the passage does not address the question's topic.
  1 = partially relevant — the passage touches the topic but does not state the rule / answer.
  2 = highly relevant — the passage states the rule, holding, or directly responsive law."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates-dir", default=str(CONFIG.eval_dir / "candidates"))
    ap.add_argument("--out", default=str(CONFIG.eval_dir / "suggestions.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="Stop after N suggestions (0 = no limit)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load queries for the prompt context.
    queries_path = CONFIG.eval_dir / "queries.jsonl"
    queries = {}
    with open(queries_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            queries[row["query_id"]] = row["query"]

    # Don't re-suggest for pairs already in the file.
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    already_done: set[tuple[str, str]] = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                already_done.add((r["query_id"], r["chunk_id"]))
    log.info("Existing suggestions: %d", len(already_done))

    cand_dir = Path(args.candidates_dir)
    if not cand_dir.exists():
        log.error("No candidates at %s — run scripts/generate_eval_candidates.py first.", cand_dir)
        return 1

    n_written = 0
    for cand_file in sorted(cand_dir.glob("*.jsonl")):
        with open(cand_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                qid, cid = row["query_id"], row["chunk_id"]
                if (qid, cid) in already_done:
                    continue
                if args.limit and n_written >= args.limit:
                    break
                query = queries.get(qid, "")
                obj = None
                for attempt in range(4):
                    try:
                        obj = chat_json(
                            messages=[
                                {"role": "system", "content": _SYSTEM},
                                {"role": "user", "content": _USER_TEMPLATE.format(query=query, text=row["text"][:2500])},
                            ],
                            temperature=0.0,
                            max_tokens=120,
                        )
                        break
                    except NoLLMConfiguredError as e:
                        log.error(str(e))
                        return 2
                    except requests.HTTPError as e:
                        if e.response is not None and e.response.status_code == 429:
                            wait = 2 ** attempt * 5   # 5s, 10s, 20s, 40s
                            log.info("429 from Groq — backing off %ds (attempt %d)", wait, attempt + 1)
                            time.sleep(wait)
                            continue
                        log.warning("HTTP error for %s/%s: %s", qid, cid, e)
                        break
                    except Exception as e:
                        log.warning("Suggestion failed for %s/%s: %s", qid, cid, e)
                        break
                if obj is None:
                    continue
                # Light throttle — Groq free tier ≈ 30 req/min for this model.
                time.sleep(2.1)
                grade = obj.get("grade")
                if grade not in (0, 1, 2):
                    log.warning("Bad grade for %s/%s: %s — skipping", qid, cid, grade)
                    continue
                rec = {
                    "query_id": qid,
                    "chunk_id": cid,
                    "suggested_grade": int(grade),
                    "reason": str(obj.get("reason", "")).strip(),
                }
                with open(out_path, "a") as out_f:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
                if n_written % 25 == 0:
                    log.info("Suggested %d so far …", n_written)

    log.info("Wrote %d suggestions to %s", n_written, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
