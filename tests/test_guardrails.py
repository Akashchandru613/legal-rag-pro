"""Tests for the guardrail logic that doesn't need a live LLM."""
from __future__ import annotations

from legalrag.guardrails.faithfulness import split_claims


def test_split_claims_basic():
    text = "Qualified immunity protects officials. The Court held this in Harlow."
    claims = split_claims(text)
    assert len(claims) == 2
    assert claims[0].startswith("Qualified")
    assert claims[1].startswith("The Court")


def test_split_claims_drops_short_fragments():
    # "Id." should be dropped, the rest should survive
    text = "The standard is reasonableness. Id. See also Harlow v. Fitzgerald."
    claims = split_claims(text)
    assert all(len(c) > 8 for c in claims)
    assert any("Harlow" in c for c in claims)


def test_split_claims_empty():
    assert split_claims("") == []
    assert split_claims("   ") == []


def test_split_claims_normalizes_whitespace():
    text = "First sentence.\n\n   Second  sentence."
    claims = split_claims(text)
    assert len(claims) == 2
    assert "  " not in claims[1]  # collapsed
