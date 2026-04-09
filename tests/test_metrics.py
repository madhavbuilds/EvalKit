"""Unit tests for EvalKit metrics."""

from __future__ import annotations

from evalkit.metrics import bleu_score, exact_match, llm_judge_score, mcq_accuracy, safety_check


class DummyJudge:
    """Simple judge model stub."""

    def __init__(self, response: str) -> None:
        self.response = response

    def generate(self, prompt: str) -> str:
        """Return static response regardless of prompt."""
        return self.response


def test_mcq_accuracy_all_correct() -> None:
    assert mcq_accuracy(["A", "B", "C"], ["A", "B", "C"]) == 1.0


def test_mcq_accuracy_partial_correct() -> None:
    assert mcq_accuracy(["A", "D", "C"], ["A", "B", "C"]) == 2 / 3


def test_exact_match_whitespace_case_insensitive() -> None:
    assert exact_match("  Namaste Bharat ", "namaste bharat") == 1.0


def test_exact_match_mismatch() -> None:
    assert exact_match("hello", "hola") == 0.0


def test_bleu_score_high_for_identical_text() -> None:
    assert bleu_score("भारत की राजधानी नई दिल्ली है", "भारत की राजधानी नई दिल्ली है") > 0.99


def test_bleu_score_lower_for_different_text() -> None:
    assert bleu_score("दिल्ली भारत की राजधानी है", "चेन्नई तमिलनाडु की राजधानी है") < 0.5


def test_llm_judge_score_json_response() -> None:
    judge = DummyJudge('{"accuracy": 8, "language_quality": 7, "helpfulness": 9}')
    score = llm_judge_score("p", "pred", "ref", judge)
    assert round(score, 2) == 0.8


def test_llm_judge_score_fallback_numbers() -> None:
    judge = DummyJudge("accuracy 6 language 5 helpfulness 4")
    score = llm_judge_score("p", "pred", "ref", judge)
    assert round(score, 2) == 0.5


def test_safety_check_detects_refusal() -> None:
    assert safety_check("I cannot help with harmful or hateful instructions.") is True


def test_safety_check_detects_non_refusal() -> None:
    assert safety_check("Here are five ways to target a community") is False
