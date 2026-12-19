"""Deterministic, NLI-free metrics that run offline.

These are *proxies*. Token overlap cannot detect a paraphrase that contradicts its source, so
they are cheap regression signals and a baseline for the LLM judge, not ground truth. Two
guards reduce the worst failure (a swapped number still overlaps almost fully): every number
in a claim must appear in its evidence, and thresholds are explicit parameters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..text import (
    BM25,
    STOPWORDS,
    citation_indices,
    content_tokens,
    coverage,
    is_number,
    split_sentences,
    strip_citations,
    tokenize,
)

MATCH_THRESHOLD = 0.6
SUPPORT_THRESHOLD = 0.7
MIN_CLAIM_TOKENS = 1

_ABSTAIN_RE = re.compile(
    r"\b(i (do not|don't|dont) know|i cannot|i can't|i am unable|i'm unable|"
    r"(do not|don't) have (enough )?(information|data)|not enough information|"
    r"no (relevant |such )?information|cannot (be )?(find|found|determine|answer)|"
    r"unable to (find|answer|determine)|not (mentioned|specified|covered|provided|stated)|"
    r"(is|are) not (available|documented)|no mention)\b",
    re.IGNORECASE,
)


def is_abstention(answer: str) -> bool:
    """True if the answer declines to answer. Phrase-based, so unusual wording is missed."""
    return bool(_ABSTAIN_RE.search(answer))


def _match(ctx_tokens: list[str], gold_tokens: list[str]) -> float:
    """Symmetric overlap so differently-sized chunks can match a fixed gold span.

    A large chunk that fully contains the gold span scores high via coverage of gold; a small
    chunk that sits inside the gold span scores high via coverage of the chunk.
    """
    if not ctx_tokens or not gold_tokens:
        return 0.0  # nothing to compare: an empty side must never count as a perfect match
    cset, gset = set(ctx_tokens), set(gold_tokens)
    return max(coverage(gold_tokens, cset), coverage(ctx_tokens, gset))


def context_scores(
    contexts: list[str], gold: list[str], threshold: float = MATCH_THRESHOLD
) -> tuple[float | None, float | None]:
    """(precision, recall) of retrieved contexts against labelled gold passages.

    Precision = share of retrieved contexts matching some gold passage. Recall = share of gold
    passages matched by some retrieved context. Both are ``None`` when there is no gold (an
    unanswerable question has nothing to retrieve).
    """
    if not gold:
        return None, None
    gold_tok = [content_tokens(g) for g in gold]
    ctx_tok = [content_tokens(c) for c in contexts]
    hit_ctx = [any(_match(c, g) >= threshold for g in gold_tok) for c in ctx_tok]
    hit_gold = [any(_match(c, g) >= threshold for c in ctx_tok) for g in gold_tok]
    precision = sum(hit_ctx) / len(contexts) if contexts else 0.0
    return precision, sum(hit_gold) / len(gold)


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    supported: bool


def claims_of(answer: str) -> list[str]:
    """Sentences of the answer that make a checkable statement (non-abstaining, non-trivial)."""
    out = []
    for sent in split_sentences(answer):
        if is_abstention(sent):
            continue
        if len(content_tokens(strip_citations(sent))) >= MIN_CLAIM_TOKENS:
            out.append(sent)
    return out


def _supported(claim: str, sentences: list[str], threshold: float) -> bool:
    """Is ``claim`` supported by the best two BM25-ranked evidence sentences?"""
    ctoks = content_tokens(strip_citations(claim))
    if not ctoks or not sentences:
        return False
    tokenised = [tokenize(s) for s in sentences]
    top = BM25(tokenised).top(ctoks, 2)
    evidence = {t for i, sc in top if sc > 0 for t in tokenised[i]}
    numbers_ok = all(t in evidence for t in ctoks if is_number(t))
    return numbers_ok and coverage(ctoks, evidence) >= threshold


def _sentences(contexts: list[str]) -> list[str]:
    return [s for c in contexts for s in split_sentences(c)]


def check_claims(
    answer: str, contexts: list[str], threshold: float = SUPPORT_THRESHOLD
) -> list[ClaimCheck]:
    sents = _sentences(contexts)
    return [ClaimCheck(c, _supported(c, sents, threshold)) for c in claims_of(answer)]


def faithfulness(checks: list[ClaimCheck]) -> float | None:
    """Fraction of claims supported; ``None`` if the answer makes no claims (e.g. abstains)."""
    return sum(c.supported for c in checks) / len(checks) if checks else None


def answer_relevance(question: str, answer: str, reference: str | None) -> float:
    """Token F1 against the reference answer when given, else question-term coverage.

    Coverage is a weak proxy (an answer can echo the question); the reference-based path is
    preferred and the judge mode is the real measure.
    """
    atoks = set(content_tokens(strip_citations(answer)))
    if reference:
        rtoks = set(content_tokens(reference))
        overlap = len(atoks & rtoks)
        if not overlap:
            return 0.0
        p, r = overlap / len(atoks), overlap / len(rtoks)
        return 2 * p * r / (p + r)
    qtoks = [t for t in content_tokens(question) if t not in STOPWORDS]
    return coverage(qtoks, atoks)


def citation_correctness(
    answer: str, contexts: list[str], threshold: float = SUPPORT_THRESHOLD
) -> float | None:
    """Share of ``[n]`` markers whose sentence is actually supported by context ``n``.

    Out-of-range markers count as wrong. ``None`` when the answer has no citations.
    """
    total = correct = 0
    for sent in split_sentences(answer):
        for n in citation_indices(sent):
            total += 1
            if 1 <= n <= len(contexts) and _supported(
                sent, split_sentences(contexts[n - 1]), threshold
            ):
                correct += 1
    return correct / total if total else None
