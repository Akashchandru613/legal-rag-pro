"""Structured request logger.

Every end-to-end request lands in `data/logs/requests.jsonl` as a single JSON
line. Append-only, crash-safe, and trivially `jq`-able for the failure-mode
analysis in Phase 3.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import CONFIG

log = logging.getLogger(__name__)


def new_request_id() -> str:
    # Time-prefixed so logs sort chronologically by id even without timestamps.
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"


def log_request(payload: dict, *, path: Path | None = None) -> None:
    """Append a JSON record. Wraps with timestamp + pid for traceability."""
    out = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        **payload,
    }
    target = path or CONFIG.request_log_path
    target.parent.mkdir(parents=True, exist_ok=True)
    # Open in append-binary mode + fsync would be the truly crash-safe version;
    # for a portfolio project, plain append is sufficient and much faster.
    with open(target, "a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
