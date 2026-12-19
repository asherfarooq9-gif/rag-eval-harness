"""A/B comparison of two runs with paired bootstrap confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass

from .judge import JudgeClient, JudgeError
from .models import ItemResult, RunResult
from .stats import BootstrapResult, paired_bootstrap

# metric label -> (per-item key, higher_is_better)
COMPARED: dict[str, tuple[str, bool]] = {
    "context_precision": ("context_precision", True),
    "context_recall": ("context_recall", True),
    "faithfulness": ("faithfulness", True),
    "hallucination_rate": ("hallucinated", False),
    "answer_relevance": ("answer_relevance", True),
    "citation_correctness": ("citation_correctness", True),
    "abstention_accuracy": ("abstention_correct", True),
    "latency_mean_s": ("latency_s", False),
}


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    higher_is_better: bool
    result: BootstrapResult | None

    @property
    def verdict(self) -> str:
        r = self.result
        if r is None or r.n < 2:
            return "not enough paired items"
        if not r.significant:
            return "difference not significant"
        better = (r.mean_diff > 0) == self.higher_is_better
        return "B significantly better" if better else "B significantly worse"


def compare_runs(
    a: RunResult, b: RunResult, n_boot: int = 5000, seed: int = 0
) -> list[MetricComparison]:
    """Compare per-item scores on the intersection of item ids (paired by id)."""
    bi = {r.id: r for r in b.items}
    pairs = [(r, bi[r.id]) for r in a.items if r.id in bi and r.error is None]
    pairs = [(x, y) for x, y in pairs if y.error is None]
    out = []
    for label, (key, hib) in COMPARED.items():
        xs, ys = [], []
        for x, y in pairs:
            vx, vy = x.metrics.get(key), y.metrics.get(key)
            if vx is not None and vy is not None:
                xs.append(vx)
                ys.append(vy)
        out.append(MetricComparison(label, hib, paired_bootstrap(xs, ys, n_boot, seed=seed)))
    return out


@dataclass(frozen=True)
class PairwiseSummary:
    wins_a: int
    wins_b: int
    ties: int
    failed: int
    longer_wins_share: float | None

    @property
    def verbosity_warning(self) -> bool:
        """Flag when the longer answer wins >75% of decided pairs: a sign of length bias."""
        return self.longer_wins_share is not None and self.longer_wins_share > 0.75


def pairwise_judge(
    items_a: list[ItemResult], items_b: list[ItemResult], judge: JudgeClient, both_orders: bool
) -> PairwiseSummary:
    bi = {r.id: r for r in items_b}
    wa = wb = ties = failed = longer = decided = 0
    for x in items_a:
        y = bi.get(x.id)
        if y is None or x.error or y.error or not x.answer or not y.answer:
            continue
        try:
            verdict = judge.pairwise(x.question, x.answer, y.answer, both_orders)
        except JudgeError:
            failed += 1
            continue
        if verdict == "tie":
            ties += 1
            continue
        wa, wb = wa + (verdict == "1"), wb + (verdict == "2")
        if len(x.answer) != len(y.answer):
            decided += 1
            winner_len, loser_len = (
                (len(x.answer), len(y.answer)) if verdict == "1" else (len(y.answer), len(x.answer))
            )
            longer += winner_len > loser_len
    return PairwiseSummary(wa, wb, ties, failed, longer / decided if decided else None)
