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


def check_gate(
    run: RunResult, fail_under: dict[str, float], fail_over: dict[str, float]
) -> list[GateCheck]:
    """A missing metric value (None) FAILS the gate: silence must not look like success."""
    checks: list[GateCheck] = []
    for kind, thresholds, allowed in (
        ("under", fail_under, HIGHER_IS_BETTER),
        ("over", fail_over, LOWER_IS_BETTER),
    ):
        for metric, thr in thresholds.items():
            if metric not in allowed:
                flag = "--fail-under" if kind == "under" else "--fail-over"
                raise ValueError(
                    f"{flag} cannot be used with {metric!r}; valid: {', '.join(allowed)}"
                )
            val = run.aggregate.get(metric)
            ok = val is not None and (val >= thr if kind == "under" else val <= thr)
            checks.append(GateCheck(metric, val, thr, kind, ok))
    return checks
