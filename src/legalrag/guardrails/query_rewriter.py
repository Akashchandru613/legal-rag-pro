"""Query rewriting for legal terminology.

Lay queries ("can cops search my car without a warrant?") miss the doctrinal
vocabulary that case law actually uses ("warrantless automobile search",
"Carroll doctrine", "exigent circumstances"). The rewriter generates:
  - a canonical rewrite using legal terminology
  - a set of expansion terms / synonyms to feed BM25

We do BOTH because lexical retrievers benefit most from synonym expansion while
dense retrievers benefit more from the canonical paraphrase.

The output is JSON-structured so we can use it programmatically and also log
the rewrite for the failure-mode analysis in Phase 3.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict

from ..llm import chat_json

log = logging.getLogger(__name__)


_PROMPT_SYSTEM = """You are a legal-research assistant. Your job is to rewrite a user's question \
into formal U.S. legal terminology and produce expansion terms for BM25 lexical search. \
Be precise: use established doctrine names, statute citations (e.g. 42 U.S.C. § 1983), \
and canonical phrasings courts use. Do NOT invent doctrines. \
If the question is already in formal legal language, return it as-is."""

_PROMPT_USER_TEMPLATE = """Original question: {query}

Return ONLY a JSON object with this exact shape:
{{
  "rewritten_query": "<formal legal paraphrase of the original question>",
  "expansion_terms": ["<term 1>", "<term 2>", "..."],
  "doctrine": "<one short label for the doctrinal area, or null>"
}}

Notes:
- expansion_terms: 4-8 short phrases (1-3 words each) — alternate phrasings, doctrine names, \
key statutes. These get OR-joined into a BM25 query, so each should be useful on its own.
- Do not include explanations outside the JSON."""


@dataclass
class RewrittenQuery:
    original: str
    rewritten: str
    expansion_terms: list[str]
    doctrine: str | None

    def lexical_query(self) -> str:
        """A keyword-friendly query for BM25: rewritten + expansion terms concatenated."""
        return " ".join([self.rewritten, *self.expansion_terms])

    def to_json(self) -> dict:
        return asdict(self)


def rewrite_query(query: str) -> RewrittenQuery:
    try:
        obj = chat_json(
            messages=[
                {"role": "system", "content": _PROMPT_SYSTEM},
                {"role": "user", "content": _PROMPT_USER_TEMPLATE.format(query=query)},
            ],
            temperature=0.0,
            max_tokens=400,
        )
    except Exception as e:
        log.warning("Query rewrite failed (%s); falling back to original query.", e)
        return RewrittenQuery(original=query, rewritten=query, expansion_terms=[], doctrine=None)

    return RewrittenQuery(
        original=query,
        rewritten=str(obj.get("rewritten_query") or query).strip(),
        expansion_terms=[str(t).strip() for t in (obj.get("expansion_terms") or []) if str(t).strip()],
        doctrine=(str(obj["doctrine"]).strip() if obj.get("doctrine") else None),
    )
