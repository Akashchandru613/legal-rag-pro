"""Centralized configuration. Override via environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    # Data locations
    data_dir: Path = REPO_ROOT / "data"
    corpus_dir: Path = REPO_ROOT / "data" / "corpus"
    indices_dir: Path = REPO_ROOT / "data" / "indices"
    eval_dir: Path = REPO_ROOT / "data" / "eval"

    # Models (all local, all free)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "BAAI/bge-reranker-base"

    # Retrieval defaults
    chunk_size: int = 512          # tokens (rough word-equivalent)
    chunk_overlap: int = 64
    top_k_first_stage: int = 50    # candidates from each retriever before fusion/rerank
    top_k_final: int = 10          # what the system ultimately returns

    # Hybrid fusion
    rrf_k: int = 60                # standard RRF constant from Cormack et al.

    # Optional external APIs (free tiers; not required for retrieval)
    courtlistener_token: str | None = field(
        default_factory=lambda: os.getenv("COURTLISTENER_TOKEN")
    )

    # LLM providers — Groq is primary (free, fast, OpenAI-compatible), Gemini secondary.
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY"))
    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    )
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))

    # Logging
    request_log_path: Path = REPO_ROOT / "data" / "logs" / "requests.jsonl"


CONFIG = Config()
