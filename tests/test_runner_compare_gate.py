import pytest

from rag_eval.adapters import AdapterError, CallableAdapter
from rag_eval.compare import compare_runs, pairwise_judge
from rag_eval.gate import check_gate, parse_thresholds
from rag_eval.judge import FakeProvider, JudgeClient
from rag_eval.models import DatasetItem, RagResponse, Usage
from rag_eval.runner import evaluate, make_cost_fn

ITEMS = [
    DatasetItem(
        id="a", question="How many devices can the Mini pair?",
        relevant_passages=["The Mini supports up to 16 paired devices at the same time."],
        reference_answer="The Mini supports up to 16 paired devices.",
    ),
    DatasetItem(id="b", question="Who is the CEO?", should_abstain=True),
]  # fmt: skip
CTX = ["The Mini supports up to 16 paired devices at the same time."]


def good(q):
    if "CEO" in q:
        return {"answer": "I don't know.", "contexts": CTX}
    return {"answer": "The Mini supports up to 16 paired devices. [1]", "contexts": CTX}


def bad(q):
    return {"answer": "The Mini supports 99 devices. It is waterproof.", "contexts": CTX}


def run(fn, name="r", **kw):
    return evaluate(ITEMS, CallableAdapter(fn), name=name, dataset_name="t.jsonl", **kw)


def test_evaluate_perfect_system():
    r = run(good)
    agg = r.aggregate
    assert agg["context_recall"] == 1.0 and agg["context_precision"] == 1.0
    assert agg["faithfulness"] == 1.0 and agg["hallucination_rate"] == 0.0
    assert agg["abstention_accuracy"] == 1.0 and agg["citation_correctness"] == 1.0
    assert agg["error_rate"] == 0.0 and agg["latency_p50_s"] is not None
    assert r.meta.mode == "lexical"


def test_evaluate_bad_system_is_penalised():
    agg = run(bad).aggregate
    assert agg["hallucination_rate"] == 1.0 and agg["faithfulness"] == 0.0
    assert agg["abstention_accuracy"] == 0.5  # answered the should-abstain item (1 of 2 right)


def test_adapter_error_counted_not_fatal():
    def flaky(q):
        if "CEO" in q:
            raise RuntimeError("x")
        return good(q)

    r = run(flaky)
    assert r.aggregate["error_rate"] == 0.5 and r.items[1].error
    assert r.aggregate["context_recall"] == 1.0  # other item still scored


def test_judge_mode_uses_fake_provider_and_records_it():
    r = run(good, judge=JudgeClient(FakeProvider()))
    assert r.meta.mode == "judge" and r.meta.judge == "fake"
    assert r.aggregate["faithfulness"] == 1.0 and r.aggregate["answer_relevance"] is not None


def test_cost_hook_uses_usage_or_char_estimate():
    fn = make_cost_fn(1.0, 2.0)
    assert fn(RagResponse(answer="x", usage=Usage(input_tokens=1000, output_tokens=500))) == 2.0
    est = fn(RagResponse(answer="a" * 400, contexts=["c" * 4000]))
    assert est == pytest.approx(1.0 + 0.2)
    r = run(good, cost_fn=lambda resp: 0.5)
    assert r.aggregate["cost_usd"] == 1.0


def test_compare_significant_vs_not_significant_message():
    many = [DatasetItem(id=f"i{k}", question="How many devices can the Mini pair?",
            relevant_passages=CTX, reference_answer=CTX[0]) for k in range(20)]  # fmt: skip
    a = evaluate(many, CallableAdapter(bad), name="A", dataset_name="t")
    b = evaluate(many, CallableAdapter(good), name="B", dataset_name="t")
    cmp = {c.metric: c for c in compare_runs(a, b, n_boot=500)}
    assert cmp["faithfulness"].verdict == "B significantly better"
    assert cmp["hallucination_rate"].verdict == "B significantly better"  # lower is better
    same = {c.metric: c for c in compare_runs(a, a, n_boot=500)}
    assert same["faithfulness"].verdict == "difference not significant"
    assert {c.metric: c for c in compare_runs(b, a, n_boot=500)}[
        "faithfulness"
    ].verdict == "B significantly worse"


def test_compare_with_one_paired_item_is_inconclusive():
    a = evaluate(ITEMS[:1], CallableAdapter(good), name="A", dataset_name="t")
    cmp = {c.metric: c for c in compare_runs(a, a)}
    assert cmp["faithfulness"].verdict in {"difference not significant", "not enough paired items"}


def test_pairwise_judge_summary_and_verbosity_flag():
    a = run(good, "A")
    b = run(bad, "B")
    summary = pairwise_judge(a.items, b.items, JudgeClient(FakeProvider()), both_orders=True)
    assert summary.wins_a + summary.wins_b + summary.ties + summary.failed <= 2
    assert not summary.verbosity_warning


def test_gate_thresholds():
    r = run(good)
    ok = check_gate(r, {"faithfulness": 0.9}, {"hallucination_rate": 0.1})
    assert all(c.passed for c in ok)
    bad_r = run(bad)
    fails = check_gate(bad_r, {"faithfulness": 0.9}, {"hallucination_rate": 0.1})
    # the extra failure_rate check passes (no failed items); only the metric checks fail
    assert not any(c.passed for c in fails if c.metric != "failure_rate")
    missing = check_gate(r, {"citation_correctness": 0.5}, {})
    assert missing[0].passed
    r.aggregate["citation_correctness"] = None
    assert not check_gate(r, {"citation_correctness": 0.5}, {})[0].passed  # None must fail


def test_gate_parsing_errors():
    assert parse_thresholds(["a=0.5", "b=1"]) == {"a": 0.5, "b": 1.0}
    with pytest.raises(ValueError, match="metric=value"):
        parse_thresholds(["oops"])
    with pytest.raises(ValueError, match="not a number"):
        parse_thresholds(["a=x"])
    with pytest.raises(ValueError, match="cannot be used"):
        check_gate(run(good), {"hallucination_rate": 0.1}, {})


def test_adapter_error_type_exported():
    assert issubclass(AdapterError, RuntimeError)


def test_run_deadline_marks_remaining_items_failed():
    import time

    from rag_eval.adapters import CallableAdapter

    def slow(q):
        time.sleep(0.05)
        return {"answer": "x", "contexts": []}

    items = [DatasetItem(id=str(i), question="q") for i in range(5)]
    run = evaluate(items, CallableAdapter(slow), name="n", dataset_name="d", deadline_s=0.06)
    errs = [r.error for r in run.items]
    assert len(run.items) == 5 and errs[0] is None
    assert any(e and "run deadline" in e for e in errs)
    assert run.aggregate["error_rate"] > 0


def _run_with_failures():
    state = {"n": 0}

    def flaky(q):
        state["n"] += 1
        if state["n"] == 2:
            raise RuntimeError("down")
        return {
            "answer": "The Hub supports 64 devices.",
            "contexts": ["The Hub supports 64 devices."],
        }

    items = [DatasetItem(id=str(i), question="How many devices?") for i in range(4)]
    return evaluate(items, CallableAdapter(flaky), name="n", dataset_name="d")


def test_counts_failed_and_scored_on_every_run():
    r = _run_with_failures()
    assert (r.meta.n_failed, r.meta.n_scored, r.meta.n_items) == (1, 3, 4)
    assert (r.n_failed, r.n_scored) == (1, 3)


def test_gate_refuses_pass_when_failures_exceed_default_limit_zero():
    r = _run_with_failures()
    checks = check_gate(r, {"context_precision": 0.0}, {})
    by = {c.metric: c for c in checks}
    assert by["failure_rate"].passed is False and by["failure_rate"].value == 0.25


def test_gate_failure_limit_is_configurable():
    r = _run_with_failures()
    ok = check_gate(r, {}, {"error_rate": 1.0}, max_failure_rate=0.25)
    assert all(c.passed for c in ok)
    with pytest.raises(ValueError, match="between 0 and 1"):
        check_gate(r, {}, {"error_rate": 1.0}, max_failure_rate=2)


def test_gate_failure_check_absent_without_thresholds():
    assert check_gate(_run_with_failures(), {}, {}) == []


def test_report_shows_n_failed_and_n_scored():
    from rag_eval.report import render_markdown

    md = render_markdown(run=_run_with_failures())
    assert "n\\_failed | 1" in md and "n\\_scored | 3" in md
