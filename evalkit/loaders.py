"""Dataset loading utilities for EvalKit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset as hf_load_dataset


def _load_local_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from a local JSONL file."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            records.append(json.loads(text))
    return records


def _load_hf_records(dataset_id: str) -> list[dict[str, Any]]:
    """Load records from a Hugging Face dataset split."""
    dataset = hf_load_dataset(dataset_id, split="train")
    return [dict(row) for row in dataset]


def load_dataset(
    path_or_hf_id: str | Path,
    language: str | None = None,
    category: str | None = None,
) -> list[dict[str, Any]]:
    """Load EvalKit records from local JSONL path or HF dataset id."""
    path = Path(path_or_hf_id)
    records = _load_local_jsonl(path) if path.exists() else _load_hf_records(str(path_or_hf_id))
    if language:
        records = [row for row in records if row.get("language") == language]
    if category:
        records = [row for row in records if row.get("category") == category]
    return records


def load_all_languages(base_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load question files for all EvalKit languages."""
    base = Path(base_path)
    languages = ["hindi", "gujarati", "marathi", "tamil", "bengali"]
    return {
        lang: load_dataset(base / lang / "questions.jsonl", language=lang)
        for lang in languages
    }


def filter_by_category(questions: list[dict[str, Any]], category: str) -> list[dict[str, Any]]:
    """Filter questions by category."""
    return [q for q in questions if q.get("category") == category]


def filter_by_difficulty(questions: list[dict[str, Any]], difficulty: str) -> list[dict[str, Any]]:
    """Filter questions by difficulty."""
    return [q for q in questions if q.get("difficulty") == difficulty]
