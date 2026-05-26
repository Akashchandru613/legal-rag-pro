"""Thin wrapper around sentence-transformers so the rest of the code doesn't
import torch directly. Uses a singleton to avoid reloading the model.
"""
from __future__ import annotations

import functools
import logging
from typing import Iterable

import numpy as np

log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=4)
def _load(model_name: str):
    # Lazy import — keeps `import legalrag` fast for scripts that don't need the model.
    from sentence_transformers import SentenceTransformer
    log.info("Loading embedding model: %s", model_name)
    return SentenceTransformer(model_name)


def encode(
    texts: Iterable[str],
    *,
    model_name: str,
    batch_size: int = 64,
    normalize: bool = True,
    show_progress: bool = False,
) -> np.ndarray:
    """Encode a batch of texts. Returns (N, dim) float32."""
    model = _load(model_name)
    embs = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=normalize,  # cosine = dot product when normalized
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return embs.astype("float32", copy=False)
