"""Regression tests for issues found in the security/code review."""

from pathlib import Path

from rag_eval.metrics.lexical import context_scores

ROOT = Path(__file__).resolve().parent.parent


def test_empty_or_stopword_only_context_is_not_a_match():
    gold = ["The hub has two ethernet ports"]
    assert context_scores(["", "the a"], gold) == (0.0, 0.0)
