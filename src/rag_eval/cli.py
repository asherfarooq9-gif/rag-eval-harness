"""Command line interface. Exit codes: 0 ok, 1 usage/runtime error, 2 regression gate failed."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import NoReturn

from pydantic import ValidationError

from . import __version__
from .adapters import Adapter, AdapterError, HttpAdapter, load_callable
from .calibrate import calibrate, load_calibration
from .compare import compare_runs, pairwise_judge
from .dataset import DatasetError, item_schema, load_dataset
from .gate import (
    GateCheck,
    check_gate,
    parse_thresholds,
    validate_failure_rate,
    validate_thresholds,
)
from .judge import JudgeClient, JudgeError, build_provider
from .logging_setup import configure_logging
from .models import RunResult
from .report import render_calibration_markdown, render_html, render_markdown
from .runner import evaluate, make_cost_fn
from .settings import Settings, load_settings

MAX_RESULTS_BYTES = 50_000_000


def _load_run(path: Path) -> RunResult:
    if not path.is_file() or path.stat().st_size > MAX_RESULTS_BYTES:
        raise ValueError(f"{path}: not a file or larger than {MAX_RESULTS_BYTES} bytes")
    try:
        return RunResult.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"{path}: not a valid results file ({exc.error_count()} errors)") from exc


_UNSAFE_STEM = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_stem(name: str) -> str:
    """Make a run name safe as a file name. Names inside results files are untrusted, so a
    name like ``../../x`` must not be able to write outside the report directory."""
    return _UNSAFE_STEM.sub("_", name).strip(".") or "report"


def _write_reports(report_dir: Path, stem: str, **kwargs: object) -> None:
    stem = safe_stem(stem)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{stem}.md").write_text(render_markdown(**kwargs), encoding="utf-8")  # type: ignore[arg-type]
    (report_dir / f"{stem}.html").write_text(render_html(**kwargs), encoding="utf-8")  # type: ignore[arg-type]
    print(f"wrote {report_dir / (stem + '.md')} and {report_dir / (stem + '.html')}")


def _judge(settings: Settings) -> JudgeClient:
    return JudgeClient(build_provider(settings), settings.judge_max_retries, settings.seed)


def _adapter(args: argparse.Namespace, settings: Settings) -> Adapter:
    if args.http:
        token = (
            settings.http_bearer_token.get_secret_value() if settings.http_bearer_token else None
        )
        return HttpAdapter(
            args.http, settings.http_timeout_s, settings.http_max_response_bytes, token,
            allow_insecure_http=args.allow_insecure_http, deadline_s=settings.http_deadline_s,
        )  # fmt: skip
    print(
        f"notice: importing and running local code from {args.callable!r}"
        + (f" (python path {args.python_path!r})" if args.python_path else "")
        + "; only use code you trust",
        file=sys.stderr,
    )
    return load_callable(args.callable, Path(args.python_path) if args.python_path else None)


def _print_gate(checks: list[GateCheck]) -> bool:
    ok = all(c.passed for c in checks)
    for c in checks:
        op = ">=" if c.kind == "under" else "<="
        value = "n/a" if c.value is None else f"{c.value:.3f}"
        print(
            f"gate {'PASS' if c.passed else 'FAIL'}: {c.metric}={value} (need {op} {c.threshold})"
        )
    return ok


def cmd_validate(args: argparse.Namespace, settings: Settings) -> int:
    items = load_dataset(Path(args.dataset), settings.max_dataset_bytes, settings.max_dataset_items)
    n_abs = sum(i.should_abstain for i in items)
    print(f"OK: {len(items)} items ({n_abs} should-abstain)")
    return 0


def cmd_schema(args: argparse.Namespace, settings: Settings) -> int:
    print(json.dumps(item_schema(), indent=2))
    return 0


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    fail_under = parse_thresholds(args.fail_under or [])
    fail_over = parse_thresholds(args.fail_over or [])
    validate_failure_rate(args.max_failure_rate)
    validate_thresholds(fail_under, fail_over)  # fail fast: before spending time or judge budget
    path = Path(args.dataset)
    items = load_dataset(path, settings.max_dataset_bytes, settings.max_dataset_items)
    judge = _judge(settings) if args.mode == "judge" else None
    priced = settings.price_in_per_1k > 0 or settings.price_out_per_1k > 0
    # unpriced runs report cost as n/a instead of a misleading 0.0
    cost_fn = make_cost_fn(settings.price_in_per_1k, settings.price_out_per_1k) if priced else None
    run = evaluate(
        items, _adapter(args, settings), name=args.name, dataset_name=path.name,
        judge=judge, cost_fn=cost_fn, deadline_s=settings.run_deadline_s,
    )  # fmt: skip
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    print(f"wrote {out}")
    for k, v in run.aggregate.items():
        print(f"  {k:22s} {'n/a' if v is None else f'{v:.4f}'}")
    print(f"  {'n_failed':22s} {run.n_failed}\n  {'n_scored':22s} {run.n_scored}")
    checks = check_gate(run, fail_under, fail_over, args.max_failure_rate)
    if args.report_dir:
        _write_reports(Path(args.report_dir), run.meta.name, run=run, gate=checks or None)
    return 0 if _print_gate(checks) else 2


def cmd_gate(args: argparse.Namespace, settings: Settings) -> int:
    run = _load_run(Path(args.results))
    fail_under = parse_thresholds(args.fail_under or [])
    fail_over = parse_thresholds(args.fail_over or [])
    if not fail_under and not fail_over:
        raise ValueError("give at least one --fail-under or --fail-over threshold")
    checks = check_gate(run, fail_under, fail_over, args.max_failure_rate)
    return 0 if _print_gate(checks) else 2


def cmd_compare(args: argparse.Namespace, settings: Settings) -> int:
    a, b = _load_run(Path(args.a)), _load_run(Path(args.b))
    if a.meta.dataset != b.meta.dataset:
        print(f"warning: datasets differ ({a.meta.dataset} vs {b.meta.dataset})", file=sys.stderr)
    cmp = compare_runs(a, b, seed=settings.seed)
    pw = (
        pairwise_judge(a.items, b.items, _judge(settings), args.both_orders)
        if args.pairwise
        else None
    )
    for c in cmp:
        r = c.result
        if r is None:
            print(f"{c.metric:22s} no paired data")
        else:
            print(
                f"{c.metric:22s} diff(B-A)={r.mean_diff:+.3g} CI=[{r.ci_low:+.3g},{r.ci_high:+.3g}]"
                f" n={r.n}  {c.verdict}"
            )
    if pw:
        print(f"pairwise: A={pw.wins_a} B={pw.wins_b} tie={pw.ties} failed={pw.failed}")
        if pw.verbosity_warning:
            print("warning: longer answers win >75% of decided pairs; suspect verbosity bias")
    if args.report_dir:
        _write_reports(
            Path(args.report_dir), f"{a.meta.name}_vs_{b.meta.name}",
            run=a, comparison=cmp, other=b, pairwise=pw,
        )  # fmt: skip
    return 0


def cmd_report(args: argparse.Namespace, settings: Settings) -> int:
    run = _load_run(Path(args.results))
    _write_reports(Path(args.report_dir), run.meta.name, run=run)
    return 0


def cmd_calibrate(args: argparse.Namespace, settings: Settings) -> int:
    items = load_calibration(Path(args.data))
    judge = _judge(settings) if args.rater == "judge" else None
    rep = calibrate(items, judge)
    print(f"rater: {rep.rater}  items scored: {rep.faithful.n}  skipped: {rep.skipped}")
    for a in rep.faithful, rep.relevant:
        kappa = "n/a" if a.kappa is None else f"{a.kappa:.2f}"
        ci = "n/a" if a.kappa_ci is None else f"[{a.kappa_ci[0]:.2f}, {a.kappa_ci[1]:.2f}]"
        print(
            f"  {a.label:9s} agreement={a.agreement:.2f} kappa={kappa} 95%CI={ci} "
            f"(TP/FP/FN/TN={a.tp}/{a.fp}/{a.fn}/{a.tn})"
        )
    if args.report_dir:
        out_dir = Path(args.report_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "calibration.md"
        target.write_text(render_calibration_markdown(rep), encoding="utf-8")
        print(f"wrote {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="rag-eval", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument(
        "--env-file",
        metavar="PATH",
        help="read RAG_EVAL_* settings from this dotenv file. ./.env is never read implicitly "
        "(set RAG_EVAL_LOAD_DOTENV=1 to opt in)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("validate", help="validate a JSONL dataset against the JSON Schema")
    s.add_argument("dataset")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("schema", help="print the dataset item JSON Schema")
    s.set_defaults(fn=cmd_schema)

    thresholds = _Parser(add_help=False)
    thresholds.add_argument("--max-failure-rate", type=float, metavar="FRAC",
                            help="gate also fails if more than FRAC of items failed (adapter or "
                                 "judge errors; default 0, so a run that silently dropped items "
                                 "cannot PASS)")  # fmt: skip
    thresholds.add_argument("--fail-under", action="append", metavar="METRIC=MIN",
                            help="exit 2 if a higher-is-better metric is below MIN")  # fmt: skip
    thresholds.add_argument("--fail-over", action="append", metavar="METRIC=MAX",
                            help="exit 2 if a lower-is-better metric is above MAX")  # fmt: skip

    s = sub.add_parser("run", parents=[thresholds], help="evaluate a RAG system on a dataset")
    s.add_argument("--dataset", required=True)
    target = s.add_mutually_exclusive_group(required=True)
    target.add_argument("--http", metavar="URL", help="POST {'question'} -> {'answer','contexts'}")
    target.add_argument(
        "--callable",
        metavar="MODULE:FUNC",
        help="python callable adapter. WARNING: imports and runs local code "
        "(arbitrary code execution); only use code you trust",
    )
    s.add_argument(
        "--python-path",
        help="directory APPENDED to sys.path for --callable "
        "(never prepended, so it cannot shadow stdlib). WARNING: code in it runs "
        "with your privileges",
    )
    s.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="allow sending RAG_EVAL_HTTP_BEARER_TOKEN over plain http:// to a non-loopback "
        "host (default: refused)",
    )
    s.add_argument("--name", required=True)
    s.add_argument("--mode", choices=["lexical", "judge"], default="lexical")
    s.add_argument("--out", required=True)
    s.add_argument("--report-dir")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("gate", parents=[thresholds], help="apply thresholds to a results file")
    s.add_argument("results")
    s.set_defaults(fn=cmd_gate)

    s = sub.add_parser("compare", help="A/B comparison with bootstrap CIs")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--pairwise", action="store_true", help="also run the pairwise judge")
    s.add_argument("--both-orders", action="store_true", help="judge both A/B orders")
    s.add_argument("--report-dir")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("report", help="render Markdown + HTML for one results file")
    s.add_argument("results")
    s.add_argument("--report-dir", required=True)
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("calibrate", help="judge-vs-human agreement (Cohen's kappa)")
    s.add_argument("--data", default="data/calibration.jsonl")
    s.add_argument("--rater", choices=["lexical", "judge"], default="lexical")
    s.add_argument("--report-dir")
    s.set_defaults(fn=cmd_calibrate)
    return p


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse exits 2 by default, but 2 means "regression gate failed" here
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(args.env_file)
        configure_logging(settings.log_level)
        return int(args.fn(args, settings))
    except (DatasetError, AdapterError, JudgeError, ValueError, OSError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
