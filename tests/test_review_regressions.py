"""Regression tests for issues found in the security/code review."""

from pathlib import Path

from rag_eval.adapters import HttpAdapter
from rag_eval.metrics.lexical import context_scores
from rag_eval.text import content_tokens

ROOT = Path(__file__).resolve().parent.parent


def test_empty_or_stopword_only_context_is_not_a_match():
    gold = ["The hub has two ethernet ports"]
    assert context_scores(["", "the a"], gold) == (0.0, 0.0)


def test_stopword_plurals_are_filtered_before_stemming():
    toks = content_tokens("Does this hub support Matter? Thanks")
    assert toks == ["hub", "support", "matter"]


def test_http_adapter_name_never_contains_credentials():
    name = HttpAdapter("https://svc:s3cret@rag.internal:8443/query?token=abc").name
    assert "s3cret" not in name and "svc" not in name and "abc" not in name
    assert name == "http:rag.internal:8443/query"
