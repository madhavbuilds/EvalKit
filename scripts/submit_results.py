"""CLI utility to submit benchmark results to leaderboard storage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {"language", "category_scores", "overall_score", "n_questions"}


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Submit EvalKit results")
    parser.add_argument("--results", required=True, help="Path to results JSON file")
    parser.add_argument("--model-name", required=True, help="Display model name")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    """Load and parse JSON file."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normalize_entries(payload: Any, model_name: str) -> list[dict[str, Any]]:
    """Validate and normalize payload entries for storage."""
    entries = payload if isinstance(payload, list) else [payload]
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each result entry must be a JSON object")
        if not REQUIRED_FIELDS.issubset(entry):
            missing = sorted(REQUIRED_FIELDS - set(entry))
            raise ValueError(f"Missing required fields: {missing}")
        row = dict(entry)
        row["model_name"] = model_name
        normalized.append(row)
    return normalized


def append_results(entries: list[dict[str, Any]], leaderboard_path: Path) -> int:
    """Append validated entries to leaderboard file and return count."""
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    if leaderboard_path.exists():
        existing = json.loads(leaderboard_path.read_text(encoding="utf-8-sig"))
        if not isinstance(existing, list):
            existing = []
    else:
        existing = []
    existing.extend(entries)
    leaderboard_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(entries)


def main() -> None:
    """CLI entrypoint for result submission."""
    args = parse_args()
    results_path = Path(args.results)
    leaderboard_path = Path("leaderboard") / "results.json"
    payload = load_json(results_path)
    entries = normalize_entries(payload, args.model_name)
    count = append_results(entries, leaderboard_path)
    print(f"Submitted {count} result(s) for model '{args.model_name}' to {leaderboard_path}")


if __name__ == "__main__":
    main()
