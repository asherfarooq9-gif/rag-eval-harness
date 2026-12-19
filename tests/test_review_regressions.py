"""Regression tests for issues found in the security/code review."""

import runpy
import sys
from pathlib import Path

import pytest

from rag_eval.adapters import HttpAdapter
from rag_eval.cli import main
from rag_eval.dataset import DatasetError, load_dataset
from rag_eval.metrics.lexical import context_scores
from rag_eval.models import ItemResult, RunMeta, RunResult
from rag_eval.report import render_markdown
from rag_eval.text import content_tokens

ROOT = Path(__file__).resolve().parent.parent


def _run(name: str, answer: str = "ok") -> RunResult:
    item = ItemResult(
        id="a", question="q", answer=answer, contexts=[], abstained=False, metrics={},
        latency_s=0.1, unsupported_claims=[answer],
    )  # fmt: skip
    meta = RunMeta(name=name, dataset="d", mode="lexical", adapter="x", created_at="t", n_items=1)
    return RunResult(meta=meta, aggregate={}, items=[item])


def _run(name: str, answer: str = "ok") -> RunResult:
    item = ItemResult(
        id="a", question="q", answer=answer, contexts=[], abstained=False, metrics={},
        latency_s=0.1, unsupported_claims=[answer],
    )  # fmt: skip
    meta = RunMeta(name=name, dataset="d", mode="lexical", adapter="x", created_at="t", n_items=1)
    return RunResult(meta=meta, aggregate={}, items=[item])


def test_markdown_report_neutralises_links_images_and_heading_injection():
    evil = "x\n## injected\n[click](https://evil.example) ![t](https://t.example/p.png) <b>"
    md = render_markdown(_run(evil, evil))
    assert "](https://evil.example)" not in md and "![" not in md.replace("\\![", "")
    assert "\n## injected" not in md and "<b>" not in md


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


def test_deeply_nested_json_line_is_a_dataset_error(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("[" * 100_000 + "]" * 100_000 + "\n")
    with pytest.raises(DatasetError):
        load_dataset(p)


def test_cli_invalid_threshold_metric_fails_before_running(tmp_path, mini_dataset, monkeypatch):
    called = []
    monkeypatch.setattr("rag_eval.cli._adapter", lambda *a, **k: called.append(1))
    rc = main(["run", "--dataset", str(mini_dataset), "--callable", "m:f", "--name", "n",
               "--out", str(tmp_path / "o.json"), "--fail-under", "context_recal=0.9"])  # fmt: skip
    assert rc == 1 and not called


def test_unpriced_run_reports_cost_as_unavailable(tmp_path, mini_dataset, monkeypatch):
    import json

    out = tmp_path / "o.json"
    rc = main(["run", "--dataset", str(mini_dataset), "--callable", "toy_rag:small_chunks",
               "--name", "n", "--out", str(out)])  # fmt: skip
    assert rc == 0 and json.loads(out.read_text())["aggregate"]["cost_usd"] is None


def test_cli_missing_callable_module_is_clean_error(tmp_path, mini_dataset, capsys):
    rc = main(["run", "--dataset", str(mini_dataset), "--callable", "nomodule_xyz:fn", "--name",
               "n", "--out", str(tmp_path / "o.json")])  # fmt: skip
    assert rc == 1 and "error:" in capsys.readouterr().err


def test_cli_bad_env_settings_is_clean_error(monkeypatch, capsys):
    monkeypatch.setenv("RAG_EVAL_LOG_LEVEL", "NOPE")
    assert main(["schema"]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_usage_error_exits_1_not_2(capsys):
    with pytest.raises(SystemExit) as ei:
        main(["run", "--bogus"])
    assert ei.value.code == 1  # 2 is reserved for "regression gate failed"


def test_toy_server_host_is_configurable(monkeypatch):
    server_path = ROOT / "examples" / "toy_rag" / "server.py"
    ns = runpy.run_path(str(server_path), run_name="not_main")
    args = ns["parse_args"](["--host", "0.0.0.0", "--port", "1"])  # noqa: S104
    assert args.host == "0.0.0.0" and ns["parse_args"]([]).host == "127.0.0.1"  # noqa: S104
    assert "toy_rag" in sys.modules
