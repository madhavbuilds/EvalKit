"""EvalKit package exports."""

from __future__ import annotations

from typing import Any

from .loaders import filter_by_category, filter_by_difficulty, load_all_languages, load_dataset
from .metrics import bleu_score, exact_match, llm_judge_score, mcq_accuracy, safety_check

__all__ = [
    "EvalResult",
    "EvalRunner",
    "bleu_score",
    "exact_match",
    "filter_by_category",
    "filter_by_difficulty",
    "llm_judge_score",
    "load_all_languages",
    "load_dataset",
    "mcq_accuracy",
    "safety_check",
]


def __getattr__(name: str) -> Any:
    """Lazy-export runner classes to avoid import-time side effects."""
    if name in {"EvalResult", "EvalRunner"}:
        from .runner import EvalResult, EvalRunner

        return {"EvalResult": EvalResult, "EvalRunner": EvalRunner}[name]
    raise AttributeError(name)
