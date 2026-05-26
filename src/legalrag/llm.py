"""Minimal LLM client.

Why hand-rolled instead of the openai/anthropic/google SDKs:
  - One file, no extra deps beyond `requests`.
  - Easy to swap providers (both Groq and Gemini have HTTP JSON APIs).
  - Easy to mock in tests.

Providers tried in order: Groq → Gemini. The first one with an API key configured wins.
If neither is configured, raises NoLLMConfiguredError with a helpful message.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Iterable

import requests

from .config import CONFIG

log = logging.getLogger(__name__)


class NoLLMConfiguredError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    raw: dict


def _groq_chat(messages: list[dict], *, temperature: float, max_tokens: int, json_mode: bool = False) -> LLMResponse:
    payload: dict = {
        "model": CONFIG.groq_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        # Groq supports OpenAI's response_format. Forces syntactically valid JSON output.
        payload["response_format"] = {"type": "json_object"}
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {CONFIG.groq_api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    if resp.status_code >= 400:
        log.warning("Groq %s: %s", resp.status_code, resp.text[:500])
    resp.raise_for_status()
    data = resp.json()
    return LLMResponse(
        text=data["choices"][0]["message"]["content"],
        provider="groq",
        model=CONFIG.groq_model,
        raw=data,
    )


def _gemini_chat(messages: list[dict], *, temperature: float, max_tokens: int) -> LLMResponse:
    # Gemini's REST API uses a slightly different format than OpenAI's. We flatten
    # the conversation into a single user turn prefixed with the system instruction,
    # since the only multi-turn cases we have are system + user.
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user_parts = [m["content"] for m in messages if m["role"] == "user"]
    prompt = (system + "\n\n" + "\n\n".join(user_parts)).strip()

    resp = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{CONFIG.gemini_model}:generateContent",
        params={"key": CONFIG.gemini_api_key},
        headers={"Content-Type": "application/json"},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        },
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return LLMResponse(text=text, provider="gemini", model=CONFIG.gemini_model, raw=data)


def chat(
    messages: list[dict],
    *,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    json_mode: bool = False,
) -> LLMResponse:
    """messages: list of {"role": "system"|"user"|"assistant", "content": str}"""
    if CONFIG.groq_api_key:
        return _groq_chat(messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode)
    if CONFIG.gemini_api_key:
        # Gemini's REST also supports JSON-mode but via a different field; for now
        # we keep prompt-level JSON instructions for Gemini and rely on the parser.
        return _gemini_chat(messages, temperature=temperature, max_tokens=max_tokens)
    raise NoLLMConfiguredError(
        "No LLM API key configured. Set GROQ_API_KEY (free tier: https://console.groq.com) "
        "or GEMINI_API_KEY (free tier: https://aistudio.google.com)."
    )


def chat_json(messages: list[dict], **kwargs) -> dict:
    """Like chat(), but the model is asked for JSON and we parse it. Robust to:
      - ```json fences
      - leading / trailing prose
      - embedded raw newlines inside string values (model didn't escape them)

    Uses the provider's JSON mode where available (Groq), which dramatically
    reduces parse failures vs prompt-only JSON instructions."""
    resp = chat(messages, json_mode=True, **kwargs)
    text = resp.text.strip()

    # Strip ```json fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]

    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object in response: {resp.text!r}")
    body = text[start:]

    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(body)
        return obj
    except json.JSONDecodeError:
        # Last-ditch: convert raw newlines inside string values to \n.
        # This handles the common failure where a model emits multi-line "reason"
        # without escaping. We only mutate characters between unescaped quotes.
        repaired = _escape_string_newlines(body)
        try:
            obj, _ = decoder.raw_decode(repaired)
            return obj
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON parse failed even after repair: {e}; body={body!r}") from e


def _escape_string_newlines(s: str) -> str:
    """Replace raw \\n, \\r, \\t inside JSON string literals with their escape sequences.
    Tracks whether we're inside an unescaped string."""
    out = []
    in_string = False
    escape = False
    for ch in s:
        if in_string:
            if escape:
                out.append(ch)
                escape = False
                continue
            if ch == "\\":
                out.append(ch); escape = True; continue
            if ch == '"':
                out.append(ch); in_string = False; continue
            if ch == "\n":
                out.append("\\n"); continue
            if ch == "\r":
                out.append("\\r"); continue
            if ch == "\t":
                out.append("\\t"); continue
            out.append(ch)
        else:
            if ch == '"':
                in_string = True
            out.append(ch)
    return "".join(out)
