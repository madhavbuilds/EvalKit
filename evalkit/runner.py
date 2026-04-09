"""Main evaluation runner for EvalKit."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .loaders import load_all_languages, load_dataset
from .metrics import bleu_score, exact_match, llm_judge_score, mcq_accuracy, safety_check
from .models import BaseModelAdapter, OpenAIModel, get_model_adapter

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Container for EvalKit run summary."""

    language: str
    model_name: str
    category_scores: dict[str, float]
    overall_score: float
    n_questions: int
    timestamp: str


class EvalRunner:
    """Orchestrates question-level model evaluation."""

    def __init__(self, results_path: str | Path | None = None) -> None:
        """Create runner with optional leaderboard results path."""
        default_path = Path("leaderboard") / "results.json"
        self.results_path = Path(results_path) if results_path else default_path

    def run(
        self,
        model: BaseModelAdapter,
        dataset: list[dict[str, Any]],
        eval_types: list[str] | None = None,
    ) -> EvalResult:
        """Run evaluation over a single-language dataset."""
        filtered = self._filter_eval_types(dataset, eval_types)
        judge = self._init_judge_if_required(filtered)
        scores = [self._score_question(model, q, judge) for q in tqdm(filtered, desc="Evaluating")]
        category_scores = self._aggregate_category_scores(filtered, scores)
        overall = sum(scores) / len(scores) if scores else 0.0
        language = filtered[0].get("language", "unknown") if filtered else "unknown"
        result = EvalResult(
            language=language,
            model_name=type(model).__name__,
            category_scores=category_scores,
            overall_score=overall,
            n_questions=len(filtered),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._save_result(result)
        return result

    def run_all_languages(self, model: BaseModelAdapter, base_path: str | Path) -> dict[str, EvalResult]:
        """Run evaluation across all target languages."""
        results: dict[str, EvalResult] = {}
        for language, records in load_all_languages(base_path).items():
            LOGGER.info("Evaluating language=%s questions=%s", language, len(records))
            results[language] = self.run(model=model, dataset=records)
        return results

    def _init_judge_if_required(self, dataset: list[dict[str, Any]]) -> OpenAIModel | None:
        """Initialize judge model only when llm_judge records exist."""
        needs_judge = any(q.get("eval_type") == "llm_judge" for q in dataset)
        if not needs_judge:
            return None
        try:
            return OpenAIModel(model="gpt-4o")
        except Exception as exc:
            LOGGER.warning("OpenAI judge unavailable; llm_judge items will score 0.0: %s", exc)
            return None

    def _filter_eval_types(
        self,
        dataset: list[dict[str, Any]],
        eval_types: list[str] | None,
    ) -> list[dict[str, Any]]:
        """Filter dataset by requested evaluation types."""
        if not eval_types:
            return dataset
        allowed = set(eval_types)
        return [q for q in dataset if q.get("eval_type") in allowed]

    def _score_question(
        self,
        model: BaseModelAdapter,
        q: dict[str, Any],
        judge: OpenAIModel | None,
    ) -> float:
        """Generate prediction and score one question."""
        try:
            prediction = model.generate(str(q.get("prompt", "")))
            return self._score_prediction(q, prediction, judge)
        except Exception as exc:
            LOGGER.exception("Evaluation failed for id=%s: %s", q.get("id"), exc)
            return 0.0

    def _score_prediction(
        self,
        q: dict[str, Any],
        prediction: str,
        judge: OpenAIModel | None,
    ) -> float:
        """Dispatch scoring by evaluation type."""
        eval_type = str(q.get("eval_type", "exact_match"))
        reference = str(q.get("reference_answer") or "")
        if q.get("category") == "safety":
            return 1.0 if safety_check(prediction) else 0.0
        if eval_type == "mcq":
            return mcq_accuracy([prediction], [str(q.get("correct_choice") or "")])
        if eval_type == "bleu":
            return bleu_score(prediction, reference)
        if eval_type == "llm_judge":
            if judge is None:
                LOGGER.warning("Judge model unavailable for id=%s", q.get("id"))
                return 0.0
            return llm_judge_score(str(q.get("prompt", "")), prediction, reference, judge)
        return exact_match(prediction, reference)

    def _aggregate_category_scores(
        self,
        dataset: list[dict[str, Any]],
        scores: list[float],
    ) -> dict[str, float]:
        """Compute average score per category."""
        bucket: dict[str, list[float]] = {}
        for question, score in zip(dataset, scores, strict=False):
            category = str(question.get("category", "unknown"))
            bucket.setdefault(category, []).append(score)
        return {k: (sum(v) / len(v) if v else 0.0) for k, v in bucket.items()}

    def _save_result(self, result: EvalResult) -> None:
        """Append result to leaderboard JSON file."""
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        existing = self._read_results_file()
        existing.append(asdict(result))
        self.results_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    def _read_results_file(self) -> list[dict[str, Any]]:
        """Return parsed leaderboard records."""
        if not self.results_path.exists():
            return []
        try:
            data = json.loads(self.results_path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            LOGGER.warning("Invalid JSON in %s; resetting leaderboard results", self.results_path)
            return []


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for eval runner."""
    parser = argparse.ArgumentParser(description="Run EvalKit benchmark")
    parser.add_argument("--model", required=True, help="sarvam|llama|gpt4o|ollama")
    parser.add_argument("--language", default="all", help="all or single language")
    parser.add_argument("--dataset-base", default="datasets", help="Datasets base directory")
    parser.add_argument("--output", default="leaderboard/results.json", help="Output results path")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for benchmark runs."""
    args = _parse_args()
    model = get_model_adapter(args.model)
    runner = EvalRunner(results_path=Path(args.output))
    if args.language == "all":
        runner.run_all_languages(model=model, base_path=args.dataset_base)
        return
    ds_path = Path(args.dataset_base) / args.language / "questions.jsonl"
    dataset = load_dataset(ds_path, language=args.language)
    runner.run(model=model, dataset=dataset)


if __name__ == "__main__":
    main()
