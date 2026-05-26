# legal-rag-pro

Production-grade legal retrieval-augmented generation over U.S. case law. Hybrid retrieval, reranking, an honest eval set, citation-faithfulness checking, and a documented failure-mode catalogue.

This is the engineering version of a RAG project — the parts most portfolios skip:

- **Hybrid retrieval** — BM25 (lexical) fused with dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`) via Reciprocal Rank Fusion.
- **Cross-encoder reranking** — `BAAI/bge-reranker-base` re-scores the top candidates jointly with the query.
- **Query rewriting** — LLM rewrites lay questions into doctrinal vocabulary + BM25 expansion terms.
- **Mandatory inline citations** — answers must cite `[chunk_id]` after every factual claim; otherwise they fail the guardrail.
- **Citation-faithfulness check** — every claim is independently verified against the retrieved sources; unsupported claims are flagged.
- **Structured request logging** — every query lands in `data/logs/requests.jsonl` with retrieval ranks, citations, faithfulness verdict, and latency breakdown.
- **An eval set with human-audited labels** — query/chunk relevance judgments graded 0/1/2, with an LLM-assist mode that suggests grades you confirm or override.
- **Ablation table** — MRR@10, NDCG@10, Recall@10 across `bm25 / dense / hybrid / hybrid+rerank`.
- **Failure-mode catalogue** — top-N wrong queries, categorized by failure type (corpus-gap / lexical-mismatch / doctrine-mismatch / embedding-blind-spot / rerank-regression / …) with diagnostic per-retriever rankings.

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 | Retrieval pipeline + eval harness + labeling UI | ✅ done |
| 2 | Query rewriting + answer generation + faithfulness + request logging | ✅ done |
| 3 | Failure-mode catalogue + analysis script | ✅ scaffolded — populated after labels exist |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# Corpus + indices
python scripts/download_huggingface.py --n 200          # no-auth alternative
# or: COURTLISTENER_TOKEN=... python scripts/download_courtlistener.py --n 500 --court scotus
python scripts/build_indices.py

# Eval labeling
python scripts/generate_eval_candidates.py --per-retriever-k 10
export GROQ_API_KEY=...   # free at console.groq.com
python scripts/prefill_labels.py        # optional: LLM pre-fills grades you'll confirm
python -m legalrag.eval.labeler         # http://localhost:5000

# Numbers
python scripts/run_ablation.py --k 10
python scripts/analyze_failures.py --top-n 20

# Run a real query through the full pipeline (LLM key required for answer + faithfulness)
python scripts/run_query.py "What is the standard for qualified immunity?"
```

## Why these design choices

- **RRF (Reciprocal Rank Fusion) over weighted score sums.** BM25 and cosine live on incompatible scales. RRF uses *rank only*, which is robust across corpora and is what every production hybrid stack (Elastic, Vespa, OpenSearch) ships with.
- **MiniLM + bge-reranker, not OpenAI/Cohere.** Local, free, CPU-runnable. A reviewer can clone, run, and reproduce every number without an API key. Only the LLM-dependent stages (rewrite, generation, faithfulness) need a free Groq or Gemini key.
- **Cross-encoder reranking applied to the *fused* top-K**, not BM25/dense separately. The reranker is the expensive step; we restrict it to candidates with evidence of relevance from at least one retriever.
- **Paragraph-aware chunking.** Legal opinions are paragraph-structured; splitting mid-clause destroys legal meaning. Greedy packing of whole paragraphs up to ~350 words with 50-word overlap.
- **Stable chunk IDs** = hash of `(doc_id, position, normalized text)`. Judgments survive re-chunking as long as the relevant passage didn't move.
- **Mandatory inline `[chunk_id]` citations in the answer prompt.** Makes faithfulness checking deterministic — we know exactly which chunks the model claims to be using, so the verifier asks per-claim "is THIS supported by THESE sources?"
- **Graceful degrade without an LLM key.** Retrieval + ablation still run end-to-end if `GROQ_API_KEY` / `GEMINI_API_KEY` aren't set. Only the LLM-touching guardrails skip.

## Eval methodology

- 20 seed queries spanning constitutional law, civil procedure, criminal procedure, and federal courts doctrine — see `data/eval/queries.jsonl`.
- For each query, candidates come from `union(top-10 BM25, top-10 dense)` so the eval set isn't biased toward whichever retriever produced it.
- Three-grade scale: `0 = not relevant`, `1 = partially relevant`, `2 = highly relevant`. NDCG uses graded relevance directly; MRR and Recall threshold at `> 0`.
- **LLM-assisted, human-audited labels.** `scripts/prefill_labels.py` produces draft grades. The labeling UI shows the suggestion as a hint — every label in `data/eval/judgments.jsonl` is a human keystroke confirming or overriding the suggestion. The methodology is documented honestly: not "200 hand-labeled from scratch" but "200 LLM-suggested, all human-audited" — a real ML practice.

## Failure-mode taxonomy

`scripts/analyze_failures.py` reads the ablation rankings and categorizes each failure (queries where the best system has MRR ≤ 0.5 or no relevant chunk in top-3) into one of:

| Tag | Meaning |
|---|---|
| `corpus-gap` | No labeled-relevant chunk exists in the corpus for this query. |
| `lexical-mismatch` | Dense found gold; BM25 missed (lay-vs-doctrine vocabulary). |
| `embedding-blind-spot` | BM25 found gold; dense missed (likely numeric / cite / proper noun). |
| `doctrine-mismatch` | Neither retriever found the gold chunk in top-30 — semantic gap. |
| `rerank-regression` | Hybrid had gold in top-5; rerank pushed it down. |
| `near-miss-chunk-boundary` | Relevant content split across chunks; no single chunk fully relevant. |
| `ambiguous-query` | Multiple valid interpretations. |

The output is `data/eval/results/failures.md` — exactly the artifact the resume needs.

## Repo layout

```
src/legalrag/
  config.py             # paths, model names, RRF constants
  data.py               # Chunk dataclass + paragraph-aware chunker
  embeddings.py         # sentence-transformers wrapper
  llm.py                # Groq + Gemini chat clients (OpenAI-compatible)
  answer.py             # Answer generator with mandatory [chunk_id] citations
  pipeline.py           # End-to-end orchestrator
  logging_.py           # Append-only JSONL request log
  retrievers/
    bm25.py             # rank-bm25 backend
    dense.py            # FAISS inner-product over normalized vectors
    hybrid.py           # RRF fusion of BM25 + dense
    rerank.py           # Cross-encoder over a base retriever
  guardrails/
    query_rewriter.py   # Lay → doctrinal query + expansion terms
    faithfulness.py     # Atomic-claim verdicts: supported / partial / unsupported
  eval/
    metrics.py          # MRR, NDCG, Recall (pure Python, unit-tested)
    harness.py          # Load judgments, run ablation, render table
    labeler.py          # Flask labeling UI with LLM suggestions
    failures.py         # Failure-mode categorization + markdown report

scripts/                # download / build / label / prefill / evaluate / analyze
data/eval/              # queries.jsonl + judgments.jsonl (committed)
data/logs/              # requests.jsonl — every pipeline run (gitignored)
tests/                  # pytest suite (16 tests, all passing)
```

## Results

<!-- ABLATION_TABLE_START -->
Evaluated on **356 human-audited relevance judgments** across 20 queries against a 11,413-chunk SCOTUS corpus.

| Config | MRR@10 | NDCG@10 | Recall@10 | p50 ms | p95 ms | N |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.9250 | 0.7811 | 0.5620 | 23 | 36 | 20 |
| dense | 0.9750 | 0.8563 | 0.5741 | 9 | 7319 | 20 |
| **hybrid** | **1.0000** | 0.7463 | 0.4820 | 34 | 41 | 20 |
| hybrid+rerank | 0.8056 | 0.5873 | 0.3851 | 2590 | 5185 | 20 |

### Key findings — surprising results worth flagging

1. **Hybrid RRF achieves perfect MRR@10 (1.0).** At least one relevant chunk is ranked #1 for every single query in the eval set. Neither BM25 nor dense alone achieves this — the two retrievers complement each other.

2. **Cross-encoder reranking HURT performance.** `bge-reranker-base` over the hybrid candidates dropped MRR from 1.0 → 0.81 and Recall from 0.48 → 0.39. This is the opposite of the conventional wisdom that rerank "always helps." Hypotheses to investigate:
   - bge-reranker is trained on general English; pre-1980s SCOTUS prose is stylistically distinctive and may be out-of-distribution.
   - The first-stage hybrid candidates are already strong (perfect MRR), leaving little room for rerank to improve and considerable room to *regress*.
   - The reranker may be miscalibrated on long, dense legal passages (>200 words/chunk).
   - **Conclusion**: don't ship rerank for this corpus without further investigation. A legal-domain cross-encoder (e.g., a fine-tune of bge-reranker on legal QA) is the obvious next experiment.

3. **Hybrid loses recall vs. individual configs** (0.48 vs 0.56–0.57). RRF fuses ranks rather than scores; when BM25 and dense disagree on the next 10 candidates after their shared top picks, RRF dilutes both and pushes some marginally-relevant chunks past rank 10. This is a known RRF tradeoff worth tuning.

4. **Latency**: BM25 ~23 ms, dense ~9 ms p50, hybrid ~34 ms, rerank +2.5 sec p50. The dense p95 of 7.3 s reflects one-time model load — once warm, search itself is ~10 ms.

Per-query results, raw rankings, and JSON output: see `data/eval/results/results.json` and `results.md`.
<!-- ABLATION_TABLE_END -->

<!-- FAILURE_SUMMARY_START -->
**6 failures** across 2 categories (queries where MRR ≤ 0.5 OR no relevant chunk in top-3 of hybrid+rerank).

| Tag | Count | Example |
|---|---|---|
| `rerank-regression` | 1 | q007 (Equal Protection): hybrid had gold @ rank 1; rerank dropped it to 9. |
| `other` | 5 | Queries with broad gold sets where hybrid+rerank ranked some but missed others — the rerank-regression pattern recurs informally. |

Full per-query failure breakdown (gold chunks, per-retriever ranks, hypotheses): `data/eval/results/failures.md`.

### What the failure analysis tells us

The `rerank-regression` tag fires whenever the cross-encoder demoted a chunk that hybrid had already placed in top-5. The aggregate metrics show this isn't an isolated case: every metric drops between hybrid and hybrid+rerank. The "other" bucket captures cases where the gold set is large (15+ relevant chunks) and rerank only surfaces a subset of them — partial regression rather than complete miss. **The right next experiment is fine-tuning the reranker on legal text, not abandoning the rerank stage entirely.**
<!-- FAILURE_SUMMARY_END -->
