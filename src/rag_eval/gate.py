"""Regression gate for CI: fail the build if a metric crosses a threshold."""

from __future__ import annotations

from dataclasses import dataclass

from .models import RunResult
from .runner import HIGHER_IS_BETTER, LOWER_IS_BETTER


@dataclass(frozen=True)
class GateCheck:
    metric: str
    value: float | None
    threshold: float
    kind: str  # "under" -> value must be >= threshold; "over" -> value must be <= threshold
    passed: bool


def parse_thresholds(specs: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for spec in specs:
        name, sep, raw = spec.partition("=")
        if not sep:
            raise ValueError(f"threshold {spec!r} must look like metric=value")
        try:
            out[name.strip()] = float(raw)
        except ValueError as exc:
            raise ValueError(f"threshold {spec!r}: {raw!r} is not a number") from exc
    return out


def validate_thresholds(fail_under: dict[str, float], fail_over: dict[str, float]) -> None:
    """Reject unknown metric names. Call before a long run so a typo cannot waste it."""
    for flag, thresholds, allowed in (
        ("--fail-under", fail_under, HIGHER_IS_BETTER),
        ("--fail-over", fail_over, LOWER_IS_BETTER),
    ):
        for metric in thresholds:
            if metric not in allowed:
                raise ValueError(
                    f"{flag} cannot be used with {metric!r}; valid: {', '.join(allowed)}"
                )


DEFAULT_MAX_FAILURE_RATE = 0.0


def validate_failure_rate(limit: float | None) -> None:
    """Reject an out-of-range --max-failure-rate. Call before a long run."""
    if limit is not None and not 0 <= limit <= 1:
        raise ValueError("--max-failure-rate must be between 0 and 1")


def check_gate(
    run: RunResult,
    fail_under: dict[str, float],
    fail_over: dict[str, float],
    max_failure_rate: float | None = None,
) -> list[GateCheck]:
    """A missing metric value (None) FAILS the gate: silence must not look like success.

    Failed items drop out of the quality averages, so a gate with any threshold also requires
    the share of failed items to be <= ``max_failure_rate`` (default 0: CI must not PASS on a
    subset of the dataset). Pass a larger limit explicitly to tolerate flaky endpoints.
    """
    validate_thresholds(fail_under, fail_over)
    checks: list[GateCheck] = []
    for kind, thresholds in (("under", fail_under), ("over", fail_over)):
        for metric, thr in thresholds.items():
            val = run.aggregate.get(metric)
            ok = val is not None and (val >= thr if kind == "under" else val <= thr)
            checks.append(GateCheck(metric, val, thr, kind, ok))
    if checks or max_failure_rate is not None:
        limit = DEFAULT_MAX_FAILURE_RATE if max_failure_rate is None else max_failure_rate
        validate_failure_rate(limit)
        rate = run.failure_rate
        checks.append(
            GateCheck("failure_rate", rate, limit, "over", rate is not None and rate <= limit)
        )
    return checks
