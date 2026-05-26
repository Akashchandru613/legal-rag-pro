"""Tests for the LLM client utilities that don't need a live API."""
from __future__ import annotations

import json
import pytest

from legalrag.llm import chat_json


def test_chat_json_strips_code_fences(monkeypatch):
    """chat_json must tolerate ```json ... ``` fenced responses."""
    from legalrag import llm

    fake = llm.LLMResponse(
        text='```json\n{"verdict": "supported", "source_ids": ["abc"]}\n```',
        provider="test", model="test", raw={},
    )
    monkeypatch.setattr(llm, "chat", lambda *a, **k: fake)
    obj = chat_json([{"role": "user", "content": "ignored"}])
    assert obj == {"verdict": "supported", "source_ids": ["abc"]}


def test_chat_json_handles_leading_prose(monkeypatch):
    """Models sometimes prepend explanations before the JSON. We should still parse it."""
    from legalrag import llm

    fake = llm.LLMResponse(
        text='Sure thing! Here is the JSON:\n{"verdict": "unsupported", "source_ids": []}',
        provider="test", model="test", raw={},
    )
    monkeypatch.setattr(llm, "chat", lambda *a, **k: fake)
    obj = chat_json([{"role": "user", "content": "ignored"}])
    assert obj["verdict"] == "unsupported"


def test_chat_json_raises_on_no_json(monkeypatch):
    from legalrag import llm

    fake = llm.LLMResponse(text="I cannot comply.", provider="test", model="test", raw={})
    monkeypatch.setattr(llm, "chat", lambda *a, **k: fake)
    with pytest.raises(ValueError):
        chat_json([{"role": "user", "content": "ignored"}])
