"""Tokenisation, sentence splitting and BM25.

Everything lexical in this package builds on these helpers. They are deliberately simple and
deterministic: the offline metrics must give the same number on every machine, with no model
download, so that a CI gate on them is stable.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|(?<=\])\s+(?=[A-Z])|\n+")
_CITATION_RE = re.compile(r"\[(\d+)\]")

_STOPWORD_TEXT = """
a an and are as at be been but by can did do does for from had has have how i if in into is it
its of on or our s so than that the their then there these they this those to was we were what
many much long yes no great question sure okay thanks please hello when where which who
whom why will with would you your
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def stem(token: str) -> str:
    """Strip a plural 's'. Crude on purpose: it only has to make 'plans' match 'plan'."""
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-cased word and number tokens (numbers keep internal '.' or ',')."""
    return [stem(t) for t in _TOKEN_RE.findall(text.lower())]


def content_tokens(text: str) -> list[str]:
    """Tokens with stopwords removed; the unit used for overlap-based metrics."""
    out = []
    for raw in _TOKEN_RE.findall(text.lower()):
        stemmed = stem(raw)
        # test the raw form too: stemming turns 'does'/'this' into 'doe'/'thi', which would escape
        if raw not in STOPWORDS and stemmed not in STOPWORDS:
            out.append(stemmed)
    return out


def is_number(token: str) -> bool:
    return token[:1].isdigit()


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub("", text)


def citation_indices(text: str) -> list[int]:
    return [int(m) for m in _CITATION_RE.findall(text)]


def split_sentences(text: str) -> list[str]:
    parts = (p.strip() for p in _SENTENCE_RE.split(text))
    return [p for p in parts if p]


def coverage(needle: list[str], haystack: set[str]) -> float:
    """Fraction of ``needle`` tokens present in ``haystack`` (1.0 for an empty needle)."""
    if not needle:
        return 1.0
    return sum(1 for t in needle if t in haystack) / len(needle)


class BM25:
    """Okapi BM25 over a small in-memory corpus of token lists."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avgdl = (sum(self.lengths) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out: list[float] = []
        for tf, dl in zip(self.docs, self.lengths, strict=True):
            s = 0.0
            for t in set(query):
                f = tf.get(t, 0)
                if f == 0:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                s += self.idf[t] * f * (self.k1 + 1) / norm
            out.append(s)
        return out

    def top(self, query: list[str], k: int) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda p: (-p[1], p[0]))
        return ranked[:k]
