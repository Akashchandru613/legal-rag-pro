"""Eval utilities. Imports are lazy so `from legalrag.eval.metrics import ...`
works without pulling in torch / sentence-transformers / faiss.
"""
from .metrics import mrr_at_k, ndcg_at_k, recall_at_k


def __getattr__(name):
    # Heavy modules (harness pulls in retrievers → torch) load on first access.
    if name in {"AblationConfig", "run_ablation", "summarize"}:
        from .harness import AblationConfig, run_ablation, summarize
        return {"AblationConfig": AblationConfig, "run_ablation": run_ablation, "summarize": summarize}[name]
    raise AttributeError(name)


__all__ = ["mrr_at_k", "ndcg_at_k", "recall_at_k", "AblationConfig", "run_ablation", "summarize"]
