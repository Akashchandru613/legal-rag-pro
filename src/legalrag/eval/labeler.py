"""Minimal labeling UI.

Reads:
  data/eval/queries.jsonl         (committed)
  data/eval/candidates/*.jsonl    (one file per query, generated)
Writes:
  data/eval/judgments.jsonl       (append-only; can resume)

Run:
  python -m legalrag.eval.labeler           # serves on http://localhost:5000

Keyboard shortcuts in the UI: 0 = not relevant, 1 = partially relevant, 2 = highly relevant,
S = skip, B = back.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from flask import Flask, jsonify, render_template_string, request

from ..config import CONFIG

log = logging.getLogger(__name__)


@dataclass
class Candidate:
    query_id: str
    query: str
    chunk_id: str
    text: str
    title: str | None
    court: str | None
    date: str | None
    source: str  # which retriever surfaced it


def _iter_candidates(eval_dir: Path) -> Iterable[Candidate]:
    queries = {}
    with open(eval_dir / "queries.jsonl") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            queries[row["query_id"]] = row["query"]

    cand_dir = eval_dir / "candidates"
    if not cand_dir.exists():
        log.warning("No candidates dir at %s — run scripts/generate_eval_candidates.py first.", cand_dir)
        return
    for f_path in sorted(cand_dir.glob("*.jsonl")):
        with open(f_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                qid = row["query_id"]
                yield Candidate(
                    query_id=qid,
                    query=queries.get(qid, "<unknown>"),
                    chunk_id=row["chunk_id"],
                    text=row["text"],
                    title=row.get("title"),
                    court=row.get("court"),
                    date=row.get("date"),
                    source=row.get("source", "?"),
                )


def _load_done(judgments_path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not judgments_path.exists():
        return done
    with open(judgments_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.add((row["query_id"], row["chunk_id"]))
    return done


def _load_suggestions(suggestions_path: Path) -> dict[tuple[str, str], dict]:
    """Optional LLM pre-fill — labeler shows these as hints, user still confirms."""
    out: dict[tuple[str, str], dict] = {}
    if not suggestions_path.exists():
        return out
    with open(suggestions_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[(r["query_id"], r["chunk_id"])] = {
                "suggested_grade": r.get("suggested_grade"),
                "reason": r.get("reason", ""),
            }
    return out


HTML = """
<!doctype html>
<html><head><title>LegalRAG labeler</title>
<style>
 body { font: 15px/1.55 -apple-system, system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1.25rem; color: #1f2937; }
 .query { background: #eef2ff; border: 1px solid #c7d2fe; border-radius: 8px; padding: 1rem; }
 .query h2 { margin: 0 0 .25rem; font-size: 1rem; color: #4338ca; text-transform: uppercase; letter-spacing: 1px; }
 .query p { margin: 0; font-size: 1.05rem; font-weight: 600; }
 .doc { margin-top: 1rem; border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem; background: #fafafa; }
 .doc .meta { color: #6b7280; font-size: 0.85rem; margin-bottom: 0.5rem; }
 .doc pre { white-space: pre-wrap; margin: 0; font: inherit; }
 .actions { margin-top: 1rem; display: flex; gap: 0.5rem; }
 button { padding: 0.7rem 1.1rem; font-size: 0.95rem; border-radius: 6px; border: 1px solid #d1d5db; background: #fff; cursor: pointer; }
 button.b0 { background: #fef2f2; }
 button.b1 { background: #fef9c3; }
 button.b2 { background: #d1fae5; }
 .progress { color: #6b7280; font-size: 0.85rem; }
 .hint { color: #6b7280; font-size: 0.8rem; margin-top: 0.5rem; }
</style></head>
<body>
 <div class="progress" id="progress"></div>
 <div class="query"><h2>Query</h2><p id="q"></p></div>
 <div class="doc">
   <div class="meta" id="meta"></div>
   <div id="suggestion" style="display:none; background:#fef3c7; border:1px solid #fcd34d; padding:0.5rem 0.75rem; border-radius:6px; font-size:0.85rem; margin-bottom:0.75rem;"></div>
   <pre id="text"></pre>
 </div>
 <div class="actions">
   <button class="b0" onclick="label(0)">0 — Not relevant</button>
   <button class="b1" onclick="label(1)">1 — Partially relevant</button>
   <button class="b2" onclick="label(2)">2 — Highly relevant</button>
   <button onclick="skip()">Skip</button>
 </div>
 <div class="hint">Shortcuts: 0 / 1 / 2 to label, S to skip.</div>
<script>
let current = null;
async function next() {
  const r = await fetch('/api/next'); const data = await r.json();
  if (data.done) { document.body.innerHTML = '<h2>All candidates labeled. Thanks.</h2>'; return; }
  current = data;
  document.getElementById('q').textContent = data.query;
  document.getElementById('text').textContent = data.text;
  document.getElementById('meta').textContent =
    [data.title, data.court, data.date, 'via ' + data.source, data.chunk_id].filter(Boolean).join(' · ');
  const sugEl = document.getElementById('suggestion');
  if (data.suggested_grade !== null && data.suggested_grade !== undefined) {
    sugEl.style.display = 'block';
    sugEl.innerHTML = '<strong>LLM suggestion: ' + data.suggested_grade + '</strong>' +
      (data.suggestion_reason ? ' — ' + data.suggestion_reason : '') +
      ' <em>(you decide; press 0 / 1 / 2 to confirm or override)</em>';
  } else {
    sugEl.style.display = 'none';
  }
  document.getElementById('progress').textContent =
    'Labeled ' + data.labeled + ' / ' + data.total + '  (remaining: ' + data.remaining + ')';
}
async function label(grade) {
  if (!current) return;
  await fetch('/api/label', { method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ query_id: current.query_id, chunk_id: current.chunk_id, grade }) });
  next();
}
function skip() { next(); }
document.addEventListener('keydown', e => {
  if (e.key === '0') label(0);
  if (e.key === '1') label(1);
  if (e.key === '2') label(2);
  if (e.key.toLowerCase() === 's') skip();
});
next();
</script>
</body></html>
"""


def create_app() -> Flask:
    app = Flask(__name__)
    judgments_path = CONFIG.eval_dir / "judgments.jsonl"
    judgments_path.parent.mkdir(parents=True, exist_ok=True)

    # Materialize the candidate stream into memory + index by what's already done.
    candidates: list[Candidate] = list(_iter_candidates(CONFIG.eval_dir))
    done = _load_done(judgments_path)
    pending = [c for c in candidates if (c.query_id, c.chunk_id) not in done]
    suggestions = _load_suggestions(CONFIG.eval_dir / "suggestions.jsonl")

    @app.get("/")
    def index():
        return render_template_string(HTML)

    @app.get("/api/next")
    def api_next():
        if not pending:
            return jsonify({"done": True})
        c = pending[0]
        sug = suggestions.get((c.query_id, c.chunk_id), {})
        return jsonify({
            "done": False,
            "query_id": c.query_id,
            "query": c.query,
            "chunk_id": c.chunk_id,
            "text": c.text,
            "title": c.title,
            "court": c.court,
            "date": c.date,
            "source": c.source,
            "suggested_grade": sug.get("suggested_grade"),
            "suggestion_reason": sug.get("reason", ""),
            "total": len(candidates),
            "remaining": len(pending),
            "labeled": len(candidates) - len(pending),
        })

    @app.post("/api/label")
    def api_label():
        payload = request.get_json(force=True)
        row = {
            "query_id": payload["query_id"],
            "chunk_id": payload["chunk_id"],
            "grade": int(payload["grade"]),
        }
        with open(judgments_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        # Pop the matching candidate
        nonlocal_pending = [c for c in pending if not (c.query_id == row["query_id"] and c.chunk_id == row["chunk_id"])]
        pending.clear()
        pending.extend(nonlocal_pending)
        return jsonify({"ok": True})

    return app


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = create_app()
    # Port 5000 is taken by macOS AirPlay Receiver — use 5050 by default.
    port = int(os.environ.get("LABELER_PORT", "5050"))
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
