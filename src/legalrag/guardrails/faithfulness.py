"""Citation-faithfulness + hallucination check.

The standard RAG failure mode: the LLM produces a fluent answer that mixes
content from the retrieved passages with parametric memory that may or may not
be correct. For legal QA this is catastrophic — a hallucinated case cite is
worse than no answer.

Strategy:
  1. Split the answer into atomic claims (one sentence ≈ one claim, with a few
     heuristics for compound sentences).
  2. For each claim, ask the LLM: "Given ONLY these sources, is this claim
     supported? Cite the source ID(s) that support it." The model returns a JSON
     verdict per claim.
  3. Aggregate into a single faithfulness score (fraction of claims supported)
     plus a list of flagged claims for the failure-mode log.

This is essentially the approach used by RAGAS / TruLens / Vectara HHEM but
inlined so we don't ship another dep and so we can audit the prompt.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, asdict, field
from typing import Sequence

from ..llm import chat_json
from ..retrievers.base import RetrievalResult

log = logging.getLogger(__name__)


_CLAIM_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def split_claims(answer: str) -> list[str]:
    """Cheap sentence splitter. Good enough for paragraph-style answers."""
    # Normalize whitespace, then split on sentence boundaries followed by Capital letter / paren.
    answer = re.sub(r"\s+", " ", answer).strip()
    if not answer:
        return []
    parts = _CLAIM_SPLIT_RE.split(answer)
    # Drop bare citations like "Id." or "Op. cit." that are pure attribution noise.
    return [p.strip() for p in parts if len(p.strip()) > 8]


_VERDICT_PROMPT_SYSTEM = """You are a strict fact-checker. You are given:
  - One CLAIM from an LLM-generated legal answer.
  - A set of numbered SOURCE passages from case-law retrieval.
Your job is to decide whether the CLAIM is supported BY THE SOURCES ALONE.
Ignore anything you 'know' from outside the sources. A claim is SUPPORTED \
only if a reasonable reader could derive it from the source text.
A claim is UNSUPPORTED if it makes any assertion (fact, holding, citation, \
date, party name, doctrine attribution) that the sources do not contain."""

_VERDICT_PROMPT_USER_TEMPLATE = """CLAIM:
{claim}

SOURCES:
{sources}

Return ONLY a JSON object with this exact shape:
{{
  "verdict": "supported" | "partial" | "unsupported",
  "source_ids": ["<id of supporting source>", "..."],
  "reason": "<one-sentence explanation>"
}}"""


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str               # supported | partial | unsupported
    source_ids: list[str] = field(default_factory=list)
    reason: str = ""

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class FaithfulnessReport:
    n_claims: int
    n_supported: int
    n_partial: int
    n_unsupported: int
    score: float            # supported / total, treating partial as 0.5
    verdicts: list[ClaimVerdict]

    @property
    def hallucinated_claims(self) -> list[ClaimVerdict]:
        return [v for v in self.verdicts if v.verdict == "unsupported"]

    def to_json(self) -> dict:
        d = asdict(self)
        d["hallucinated_claims"] = [v.to_json() for v in self.hallucinated_claims]
        return d


def _format_sources(retrieved: Sequence[RetrievalResult]) -> str:
    lines = []
    for r in retrieved:
        lines.append(f"[{r.chunk.chunk_id}] {r.chunk.text}")
    return "\n\n".join(lines)


def check_faithfulness(
    answer: str,
    retrieved: Sequence[RetrievalResult],
) -> FaithfulnessReport:
    claims = split_claims(answer)
    sources_text = _format_sources(retrieved)
    verdicts: list[ClaimVerdict] = []

    for claim in claims:
        try:
            obj = chat_json(
                messages=[
                    {"role": "system", "content": _VERDICT_PROMPT_SYSTEM},
                    {"role": "user", "content": _VERDICT_PROMPT_USER_TEMPLATE.format(
                        claim=claim, sources=sources_text,
                    )},
                ],
                temperature=0.0,
                max_tokens=200,
            )
            verdict = str(obj.get("verdict", "unsupported")).lower().strip()
            if verdict not in {"supported", "partial", "unsupported"}:
                verdict = "unsupported"
            verdicts.append(ClaimVerdict(
                claim=claim,
                verdict=verdict,
                source_ids=[str(s) for s in (obj.get("source_ids") or [])],
                reason=str(obj.get("reason", "")).strip(),
            ))
        except Exception as e:
            log.warning("Faithfulness check failed for a claim (%s); marking unsupported.", e)
            verdicts.append(ClaimVerdict(
                claim=claim,
                verdict="unsupported",
                reason=f"checker_error: {e}",
            ))

    n_supported = sum(1 for v in verdicts if v.verdict == "supported")
    n_partial = sum(1 for v in verdicts if v.verdict == "partial")
    n_unsupported = sum(1 for v in verdicts if v.verdict == "unsupported")
    total = max(1, len(verdicts))
    score = (n_supported + 0.5 * n_partial) / total

    return FaithfulnessReport(
        n_claims=len(verdicts),
        n_supported=n_supported,
        n_partial=n_partial,
        n_unsupported=n_unsupported,
        score=score,
        verdicts=verdicts,
    )
