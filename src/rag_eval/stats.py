"""Small statistics helpers: percentiles, paired bootstrap, Cohen's kappa."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


def mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def percentile(xs: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in [0, 100]). With n<20, p95 is mostly the max."""
    if not xs:
        return None
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass(frozen=True)
class BootstrapResult:
    n: int
    mean_diff: float
    ci_low: float
    ci_high: float

    @property
    def significant(self) -> bool:
        """True iff the CI excludes 0. Wide CIs on tiny n usually will not."""
        return self.ci_low > 0 or self.ci_high < 0


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 5000, alpha: float = 0.05, seed: int = 0
) -> BootstrapResult | None:
    """Percentile bootstrap CI for mean(b - a) over paired per-item scores.

    Resampling *items* (not the two lists independently) keeps the pairing, which is what
    removes between-question difficulty from the comparison.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    if not a:
        return None
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)  # noqa: S311  # nosec B311
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(n_boot * alpha / 2)]
    hi = means[min(n_boot - 1, int(n_boot * (1 - alpha / 2)))]
    return BootstrapResult(n, sum(diffs) / n, lo, hi)


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """Cohen's kappa for two binary raters. ``None`` when chance agreement is 1 (undefined)."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if math.isclose(pe, 1.0):
        return None
    return (po - pe) / (1 - pe)


def kappa_interval(
    a: Sequence[bool], b: Sequence[bool], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float] | None:
    """Bootstrap 95% interval for kappa; shows how little 30 labels can pin down."""
    rng = random.Random(seed)  # noqa: S311  # nosec B311
    n = len(a)
    ks: list[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([a[i] for i in idx], [b[i] for i in idx])
        if k is not None:
            ks.append(k)
    if len(ks) < n_boot // 2:
        return None
    ks.sort()
    return ks[int(len(ks) * 0.025)], ks[min(len(ks) - 1, int(len(ks) * 0.975))]
