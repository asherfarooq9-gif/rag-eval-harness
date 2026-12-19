"""Markdown and HTML reports. All dynamic text is HTML-escaped (answers are untrusted)."""

from __future__ import annotations

import html
import re

from .calibrate import CalibrationReport
from .compare import MetricComparison, PairwiseSummary
from .gate import GateCheck
from .models import RunResult

_ROWS = [
    ("context_precision", "Context precision"),
    ("context_recall", "Context recall"),
    ("faithfulness", "Faithfulness"),
    ("hallucination_rate", "Hallucination rate (lower better)"),
    ("answer_relevance", "Answer relevance"),
    ("citation_correctness", "Citation correctness"),
    ("abstention_accuracy", "Abstention accuracy"),
    ("latency_p50_s", "Latency p50 (ms)"),
    ("latency_p95_s", "Latency p95 (ms)"),
    ("cost_usd", "Cost estimate (USD)"),
    ("error_rate", "Error rate"),
]
NOTE = (
    "Small-sample warning: with few items, differences of several points are within noise. "
    "Check the confidence intervals before drawing conclusions."
)


def fmt(v: float | None, digits: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _metric_cell(run: RunResult, key: str) -> str:
    value = run.aggregate.get(key)
    if value is not None and key.startswith("latency"):
        return fmt(value * 1000, 2)  # seconds -> ms; toy systems are far below 1 s
    return fmt(value)


_MD_SPECIAL = re.compile(r"([\\`*_\[\]()!|~#])")


def md_escape(text: str) -> str:
    """Neutralise Markdown/HTML syntax in untrusted text (answers, run names, claims)."""
    flat = " ".join(text.split())
    return _MD_SPECIAL.sub(r"\\\1", flat).replace("<", "&lt;").replace(">", "&gt;")


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(md_escape(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _html_table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _sections(
    run: RunResult,
    comparison: list[MetricComparison] | None,
    other: RunResult | None,
    pairwise: PairwiseSummary | None,
    gate: list[GateCheck] | None,
    calibration: CalibrationReport | None,
) -> list[tuple[str, list[str], list[list[str]], str]]:
    """(title, headers, rows, free-text note) for every section, shared by both renderers."""
    meta = run.meta
    out: list[tuple[str, list[str], list[list[str]], str]] = [
        (
            "Run",
            ["field", "value"],
            [
                ["name", meta.name], ["dataset", meta.dataset], ["mode", meta.mode],
                ["adapter", meta.adapter], ["judge", meta.judge or "-"],
                ["items", str(meta.n_items)], ["n_scored", str(run.n_scored)],
                ["n_failed", str(run.n_failed)], ["created", meta.created_at],
            ],
            "",
        ),
        (
            "Metrics",
            ["metric", "value"],
            [[label, _metric_cell(run, k)] for k, label in _ROWS],
            NOTE,
        ),
    ]  # fmt: skip
    if comparison and other:
        rows = [
            [c.metric, "n/a", "n/a", "n/a", c.verdict]
            if c.result is None
            else [
                c.metric,
                f"{c.result.mean_diff:+.3g}",
                f"[{c.result.ci_low:+.3g}, {c.result.ci_high:+.3g}]",
                str(c.result.n),
                c.verdict,
            ]
            for c in comparison
        ]
        out.append(
            (
                f"A/B: {meta.name} (A) vs {other.meta.name} (B)",
                ["metric", "mean diff (B-A)", "95% bootstrap CI", "paired n", "verdict"],
                rows,
                "Paired bootstrap over items (5000 resamples). " + NOTE,
            )
        )
    if pairwise:
        out.append(
            (
                "Pairwise judge",
                ["A wins", "B wins", "ties", "judge failures", "longer-answer win share"],
                [[str(pairwise.wins_a), str(pairwise.wins_b), str(pairwise.ties),
                  str(pairwise.failed), fmt(pairwise.longer_wins_share, 2)]],
                "WARNING: verbosity bias suspected." if pairwise.verbosity_warning else "",
            )
        )  # fmt: skip
    if gate:
        out.append(
            (
                "Regression gate",
                ["metric", "value", "rule", "result"],
                [[g.metric, fmt(g.value),
                  f"{'>=' if g.kind == 'under' else '<='} {g.threshold}",
                  "PASS" if g.passed else "FAIL"] for g in gate],
                "",
            )
        )  # fmt: skip
    if calibration:
        out.append(_calibration_section(calibration))
    failed = [r for r in run.items if r.unsupported_claims or r.error]
    out.append(
        (
            "Items needing attention",
            ["id", "issue"],
            [[r.id, r.error or "unsupported: " + " | ".join(r.unsupported_claims)[:300]]
             for r in failed[:30]],
            f"{len(failed)} item(s) flagged; first 30 shown." if failed else "None flagged.",
        )
    )  # fmt: skip
    return out


def _calibration_section(c: CalibrationReport) -> tuple[str, list[str], list[list[str]], str]:
    rows = []
    for a in (c.faithful, c.relevant):
        ci = f"[{a.kappa_ci[0]:.2f}, {a.kappa_ci[1]:.2f}]" if a.kappa_ci else "n/a"
        rows.append([a.label, str(a.n), f"{a.agreement:.2f}", fmt(a.kappa, 2), ci,
                     f"{a.tp}/{a.fp}/{a.fn}/{a.tn}"])  # fmt: skip
    return (
        f"Calibration vs human labels ({c.rater})",
        ["property", "n", "agreement", "kappa", "kappa 95% CI", "TP/FP/FN/TN"],
        rows,
        "Rough guide (Landis & Koch): below 0.4 poor to fair, 0.4-0.6 moderate, above 0.6 "
        "substantial. n is small, so read the interval, not the point value.",
    )


def render_markdown(
    run: RunResult,
    comparison: list[MetricComparison] | None = None,
    other: RunResult | None = None,
    pairwise: PairwiseSummary | None = None,
    gate: list[GateCheck] | None = None,
    calibration: CalibrationReport | None = None,
) -> str:
    parts = [f"# RAG evaluation report: {md_escape(run.meta.name)}\n"]
    for title, headers, rows, note in _sections(
        run, comparison, other, pairwise, gate, calibration
    ):
        parts.append(f"## {md_escape(title)}\n")
        if rows:
            parts.append(_md_table(headers, rows) + "\n")
        if note:
            parts.append(f"_{md_escape(note)}_\n")
    return "\n".join(parts)


_CSS = (
    "body{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;"
    "color:#1b1f23}table{border-collapse:collapse;margin:.5rem 0 1rem;width:100%}"
    "th,td{border:1px solid #d0d7de;padding:.35rem .6rem;text-align:left}"
    "th{background:#f6f8fa}.note{color:#57606a;font-style:italic}"
)


def render_html(
    run: RunResult,
    comparison: list[MetricComparison] | None = None,
    other: RunResult | None = None,
    pairwise: PairwiseSummary | None = None,
    gate: list[GateCheck] | None = None,
    calibration: CalibrationReport | None = None,
) -> str:
    body = [f"<h1>RAG evaluation report: {html.escape(run.meta.name)}</h1>"]
    for title, headers, rows, note in _sections(
        run, comparison, other, pairwise, gate, calibration
    ):
        body.append(f"<h2>{html.escape(title)}</h2>")
        if rows:
            body.append(_html_table(headers, rows))
        if note:
            body.append(f'<p class="note">{html.escape(note)}</p>')
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        f"<title>RAG evaluation report</title><style>{_CSS}</style></head><body>"
        + "".join(body)
        + "</body></html>"
    )


def render_calibration_markdown(calibration: CalibrationReport) -> str:
    title, headers, rows, note = _calibration_section(calibration)
    return f"# {md_escape(title)}\n\n{_md_table(headers, rows)}\n\n_{md_escape(note)}_\n"
