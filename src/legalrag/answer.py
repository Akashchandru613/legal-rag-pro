"""Answer generation over retrieved passages.

Prompt design choices:
  - System message names the persona ("legal research assistant") AND restricts
    behavior ("answer ONLY from the provided sources"). The dual framing matters
    because models trained to be helpful will otherwise fall back on parametric
    knowledge for "easy" legal questions.
  - Sources are numbered with their chunk_id so the model can cite by id.
  - We ask for inline citations of the form [<chunk_id>] after each statement.
  - Temperature 0.1: deterministic enough to be testable, not 0 because greedy
    decoding occasionally produces degenerate loops on legal text.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

from .llm import LLMResponse, chat
from .retrievers.base import RetrievalResult

log = logging.getLogger(__name__)


_ANSWER_SYSTEM = """You are a legal-research assistant. You answer questions using ONLY \
the provided source passages, which are excerpts from U.S. case law. \

Rules you MUST follow:
  1. If the sources do not contain the answer, say so explicitly. Do not guess.
  2. After every factual statement, cite the supporting source(s) inline as [chunk_id].
  3. Do not introduce case names, dates, or holdings that do not appear in the sources.
  4. Prefer quoting short passages over paraphrasing when the exact wording matters.
  5. Keep the answer to 3-6 sentences unless the question genuinely requires more."""


_ANSWER_USER_TEMPLATE = """Question: {query}

Sources:
{sources}

Answer the question using only the sources above. Cite inline as [chunk_id]."""


def _format_sources(retrieved: Sequence[RetrievalResult]) -> str:
    blocks = []
    for r in retrieved:
        header = f"[{r.chunk.chunk_id}]"
        meta_bits = [r.chunk.title, r.chunk.court, r.chunk.date]
        meta = " · ".join(b for b in meta_bits if b)
        if meta:
            header = f"{header} ({meta})"
        blocks.append(f"{header}\n{r.chunk.text}")
    return "\n\n".join(blocks)


@dataclass
class Answer:
    query: str
    text: str
    cited_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    raw_llm: LLMResponse


def generate_answer(
    query: str,
    retrieved: Sequence[RetrievalResult],
    *,
    temperature: float = 0.1,
    max_tokens: int = 700,
) -> Answer:
    if not retrieved:
        return Answer(
            query=query,
            text="The corpus contains no relevant material to answer this question.",
            cited_chunk_ids=[],
            retrieved_chunk_ids=[],
            raw_llm=LLMResponse(text="", provider="none", model="none", raw={}),
        )

    sources_text = _format_sources(retrieved)
    resp = chat(
        messages=[
            {"role": "system", "content": _ANSWER_SYSTEM},
            {"role": "user", "content": _ANSWER_USER_TEMPLATE.format(query=query, sources=sources_text)},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # Parse out cited chunk ids — we look for any [id] that matches a retrieved chunk.
    retrieved_ids = {r.chunk.chunk_id for r in retrieved}
    cited = []
    for cid in retrieved_ids:
        if f"[{cid}]" in resp.text:
            cited.append(cid)

    return Answer(
        query=query,
        text=resp.text.strip(),
        cited_chunk_ids=cited,
        retrieved_chunk_ids=[r.chunk.chunk_id for r in retrieved],
        raw_llm=resp,
    )
