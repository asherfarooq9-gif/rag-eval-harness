import pytest

from rag_eval.calibrate import agreement, calibrate, load_calibration
from rag_eval.compare import MetricComparison
from rag_eval.gate import GateCheck
from rag_eval.judge import FakeProvider, JudgeClient
from rag_eval.models import ItemResult, RunMeta, RunResult
from rag_eval.report import render_calibration_markdown, render_html, render_markdown
from rag_eval.stats import paired_bootstrap


def test_calibration_file_has_30_items_with_both_labels(calibration_file):
    items = load_calibration(calibration_file)
    assert len(items) == 30
    assert 10 <= sum(i.human_faithful for i in items) <= 20
    assert any("CEO" in i.question for i in items)  # unanswerable questions are present


def test_agreement_math():
    a = agreement("x", [True, True, False, False], [True, False, False, False])
    assert (a.tp, a.fn, a.tn, a.fp) == (1, 1, 2, 0) and a.agreement == 0.75


def test_calibrate_lexical_and_fake_judge_run(calibration_file):
    items = load_calibration(calibration_file)
    lex = calibrate(items, None)
    fake = calibrate(items, JudgeClient(FakeProvider()))
    assert lex.rater == "lexical" and fake.rater == "judge:fake"
    assert lex.faithful.n == 30 and fake.relevant.n == 30
    # measured, deterministic values (regression guard for the documented README numbers)
    assert round(lex.faithful.kappa or 0, 2) == 0.37
    assert round(lex.relevant.kappa or 0, 2) == 0.21


def test_calibration_rejects_bad_file(tmp_path):
    p = tmp_path / "c.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="jsonl"):
        load_calibration(p)


def make_run(name="<script>alert(1)</script>"):
    item = ItemResult(
        id="i1", question="q", answer='<img src=x onerror="evil()">', contexts=[],
        abstained=False, metrics={}, latency_s=0.1,
        unsupported_claims=['<b>bold</b> | pipe'],
    )  # fmt: skip
    meta = RunMeta(name=name, dataset="d", mode="lexical", adapter="a", created_at="t", n_items=1)
    return RunResult(meta=meta, aggregate={"faithfulness": 0.5, "cost_usd": None}, items=[item])


def test_html_report_escapes_untrusted_text():
    out = render_html(make_run())
    assert "<script>alert(1)</script>" not in out and "&lt;script&gt;" in out
    assert "<b>bold</b>" not in out and "Content-Security-Policy" in out


def test_markdown_report_sections_and_not_significant_message():
    run = make_run("A")
    res = paired_bootstrap([0.1, 0.9, 0.5, 0.7], [0.2, 0.8, 0.5, 0.7])
    cmp = [MetricComparison("faithfulness", True, res), MetricComparison("x", True, None)]
    gate = [GateCheck("faithfulness", 0.5, 0.9, "under", False)]
    md = render_markdown(run, cmp, make_run("B"), None, gate)
    assert "difference not significant" in md and "FAIL" in md and "Small-sample warning" in md
    assert "unsupported: &lt;b&gt;bold&lt;/b&gt; \\| pipe" in md  # html and pipe neutralised
    assert "n/a" in md


def test_calibration_markdown(calibration_file):
    rep = calibrate(load_calibration(calibration_file), None)
    md = render_calibration_markdown(rep)
    assert "kappa" in md and "lexical" in md
