"""Run the failure-mode analysis over the ablation rankings.

Prereqs:
  - scripts/run_ablation.py has been run, producing data/eval/results/results.json
    (the per-query rankings live there).

Output:
  - data/eval/results/failures.md   — the failure catalogue (human-readable)
  - data/eval/results/failures.json — same data, machine-readable

Usage:
  python scripts/analyze_failures.py --top-n 20
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legalrag.config import CONFIG
from legalrag.data import load_corpus_jsonl
from legalrag.eval.failures import build_failure_report, render_failure_markdown
from legalrag.eval.harness import load_judgments


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-json", default=str(CONFIG.eval_dir / "results" / "results.json"))
    ap.add_argument("--corpus", default=None, help="Corpus JSONL (default: any in data/corpus/)")
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--out-dir", default=str(CONFIG.eval_dir / "results"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    results_path = Path(args.results_json)
    if not results_path.exists():
        print(f"ERROR: {results_path} not found. Run scripts/run_ablation.py first.", file=sys.stderr)
        return 1

    with open(results_path) as f:
        ablation = json.load(f)

    # Reshape into {config_name: {query_id: ranking}}
    rankings_per_config: dict[str, dict[str, list[str]]] = {}
    for cfg_name, cfg_result in ablation.items():
        rankings_per_config[cfg_name] = {
            row["query_id"]: row["ranked"]
            for row in cfg_result.get("per_query", [])
        }

    eval_queries = load_judgments(
        CONFIG.eval_dir / "queries.jsonl",
        CONFIG.eval_dir / "judgments.jsonl",
    )

    # Build chunks_by_id from the corpus(es) for context.
    corpus_paths = []
    if args.corpus:
        corpus_paths.append(Path(args.corpus))
    else:
        corpus_paths.extend(CONFIG.corpus_dir.glob("*.jsonl"))
    chunks_by_id = {}
    for cp in corpus_paths:
        for c in load_corpus_jsonl(cp):
            chunks_by_id[c.chunk_id] = c

    failures = build_failure_report(
        eval_queries=eval_queries,
        rankings_per_config=rankings_per_config,
        chunks_by_id=chunks_by_id,
        top_n=args.top_n,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "failures.md"
    json_path = out_dir / "failures.json"
    md_path.write_text(render_failure_markdown(failures, chunks_by_id))
    json_path.write_text(json.dumps([f.to_json() for f in failures], indent=2, default=str))

    print(f"Wrote {md_path} and {json_path}")
    print(f"\nFailure summary: {len(failures)} cases")
    from collections import Counter
    tag_counts = Counter(f.tag for f in failures)
    for tag, n in tag_counts.most_common():
        print(f"  {tag}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
