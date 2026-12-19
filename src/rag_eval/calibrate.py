"""Judge-vs-human calibration: how far can you trust an automatic metric?

Run this *before* trusting judge numbers, and again whenever you change judge model or prompt.
Humans label each (question, contexts, answer) triple for two binary properties: is every
claim supported (faithful), and does the answer address the question (relevant). We report raw
agreement and Cohen's kappa (agreement beyond chance) with a bootstrap interval, because with
~30 items a single kappa value is far less certain than it looks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .judge import JudgeClient, JudgeError
from .metrics import lexical
from .stats import cohen_kappa, kappa_interval

RELEVANT_MIN_SCORE = 4  # judge score >= 4 of 5 counts as "relevant"
LEXICAL_RELEVANT_MIN = 0.5  # fixed a priori, not tuned on the calibration set


class CalibrationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    contexts: list[str]
    answer: str
    human_faithful: bool
    human_relevant: bool
    note: str = ""


@dataclass(frozen=True)
class Agreement:
    label: str
    n: int
    agreement: float
    kappa: float | None
    kappa_ci: tuple[float, float] | None
    tp: int
    fp: int
    fn: int
    tn: int


@dataclass(frozen=True)
class CalibrationReport:
    rater: str
    faithful: Agreement
    relevant: Agreement
    skipped: int


def load_calibration(path: Path, max_bytes: int = 1_000_000) -> list[CalibrationItem]:
    if path.suffix != ".jsonl" or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError(f"{path}: must be an existing .jsonl file under {max_bytes} bytes")
    items = [
        CalibrationItem.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len({i.id for i in items}) != len(items):
        raise ValueError("duplicate ids in calibration file")
    return items


def agreement(label: str, human: list[bool], auto: list[bool]) -> Agreement:
    n = len(human)
    pairs = list(zip(human, auto, strict=True))
    return Agreement(
        label=label,
        n=n,
        agreement=sum(h == a for h, a in pairs) / n,
        kappa=cohen_kappa(human, auto),
        kappa_ci=kappa_interval(human, auto),
        tp=sum(h and a for h, a in pairs),
        fp=sum((not h) and a for h, a in pairs),
        fn=sum(h and not a for h, a in pairs),
        tn=sum((not h) and (not a) for h, a in pairs),
    )


def calibrate(items: list[CalibrationItem], judge: JudgeClient | None) -> CalibrationReport:
    """Score every item with the lexical metrics (``judge=None``) or the judge."""
    hf: list[bool] = []
    af: list[bool] = []
    hr: list[bool] = []
    ar: list[bool] = []
    skipped = 0
    for it in items:
        try:
            faithful, relevant = _auto_labels(it, judge)
        except JudgeError:
            skipped += 1
            continue
        hf.append(it.human_faithful)
        af.append(faithful)
        hr.append(it.human_relevant)
        ar.append(relevant)
    if not hf:
        raise JudgeError("judge failed on every calibration item")
    rater = f"judge:{judge.provider.name}" if judge else "lexical"
    return CalibrationReport(
        rater, agreement("faithful", hf, af), agreement("relevant", hr, ar), skipped
    )


def _auto_labels(it: CalibrationItem, judge: JudgeClient | None) -> tuple[bool, bool]:
    if judge is None:
        checks = lexical.check_claims(it.answer, it.contexts)
        faithful = all(c.supported for c in checks)
        if lexical.is_abstention(it.answer):
            relevant = True  # judged against the human label; abstention scoring is separate
        else:
            relevant = (
                lexical.answer_relevance(it.question, it.answer, None) >= LEXICAL_RELEVANT_MIN
            )
        return faithful, relevant
    claims = judge.faithfulness(it.question, it.answer, it.contexts)
    score = judge.relevance(it.question, it.answer)
    return all(s for _, s in claims), score >= RELEVANT_MIN_SCORE
