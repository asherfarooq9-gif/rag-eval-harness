"""Run an adapter over a dataset and compute per-item and aggregate metrics."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime

from .adapters import Adapter, AdapterError
from .judge import JudgeClient, JudgeError
from .metrics import lexical
from .models import DatasetItem, ItemResult, RagResponse, RunMeta, RunResult
from .stats import mean, percentile

log = logging.getLogger("rag_eval.runner")

CostFn = Callable[[RagResponse], float]
HIGHER_IS_BETTER = (
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevance",
    "citation_correctness",
    "abstention_accuracy",
)
LOWER_IS_BETTER = ("hallucination_rate", "latency_p50_s", "latency_p95_s", "error_rate", "cost_usd")


def make_cost_fn(price_in_per_1k: float, price_out_per_1k: float) -> CostFn:
    """Default cost hook: reported token usage, else ~4 chars/token on answer + contexts.

    The fallback is a rough estimate and is only meaningful if you set non-zero prices.
    Replace it with any ``RagResponse -> USD`` callable via ``evaluate(cost_fn=...)``.
    """

    def cost(resp: RagResponse) -> float:
        if resp.usage is not None:
            tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
        else:
            tin = sum(len(c) for c in resp.contexts) // 4
            tout = len(resp.answer) // 4
        return tin / 1000 * price_in_per_1k + tout / 1000 * price_out_per_1k

    return cost


def evaluate(
    items: list[DatasetItem],
    adapter: Adapter,
    *,
    name: str,
    dataset_name: str,
    judge: JudgeClient | None = None,
    cost_fn: CostFn | None = None,
    deadline_s: float | None = None,
) -> RunResult:
    """Evaluate every item. ``deadline_s`` is an optional wall-clock cap for the whole run:
    items not started in time are recorded as failed (never silently dropped). It is checked
    between items, so one hung callable or judge call can still outlast it."""
    started = time.monotonic()
    results = []
    for it in items:
        if deadline_s is not None and time.monotonic() - started > deadline_s:
            results.append(_failed(it, f"run deadline of {deadline_s}s exceeded"))
        else:
            results.append(_evaluate_item(it, adapter, judge, cost_fn))
    meta = RunMeta(
        name=name,
        dataset=dataset_name,
        mode="judge" if judge else "lexical",
        adapter=adapter.name,
        judge=judge.provider.name if judge else None,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        n_items=len(items),
    )
    run = RunResult(meta=meta, aggregate=aggregate(results), items=results)
    run.meta.n_failed, run.meta.n_scored = run.n_failed, run.n_scored
    return run


def _failed(item: DatasetItem, error: str) -> ItemResult:
    return ItemResult(
        id=item.id, question=item.question, answer="", contexts=[], abstained=False,
        metrics={}, latency_s=None, error=error,
    )  # fmt: skip


def _evaluate_item(
    item: DatasetItem, adapter: Adapter, judge: JudgeClient | None, cost_fn: CostFn | None
) -> ItemResult:
    start = time.perf_counter()
    try:
        resp = adapter.query(item.question)
    except AdapterError as exc:
        log.warning("adapter failed", extra={"ctx": {"id": item.id, "err": str(exc)}})
        return _failed(item, str(exc))
    latency = time.perf_counter() - start
    abstained = lexical.is_abstention(resp.answer)
    m: dict[str, float | None] = {"latency_s": latency}
    m["context_precision"], m["context_recall"] = lexical.context_scores(
        resp.contexts, item.relevant_passages
    )
    m["abstention_correct"] = float(abstained == item.should_abstain)
    if cost_fn:
        m["cost_usd"] = cost_fn(resp)

    unsupported: list[str] = []
    errors: list[str] = []
    if judge is None:
        checks = lexical.check_claims(resp.answer, resp.contexts)
        m["faithfulness"] = lexical.faithfulness(checks)
        unsupported = [c.claim for c in checks if not c.supported]
        m["answer_relevance"] = (
            None if item.should_abstain
            else lexical.answer_relevance(item.question, resp.answer, item.reference_answer)
        )  # fmt: skip
    else:
        try:
            judged = judge.faithfulness(item.question, resp.answer, resp.contexts)
            m["faithfulness"] = sum(s for _, s in judged) / len(judged) if judged else None
            unsupported = [t for t, s in judged if not s]
        except JudgeError as exc:
            errors.append(f"judge faithfulness: {exc}")
            m["faithfulness"] = None
        try:
            m["answer_relevance"] = (
                None
                if item.should_abstain
                else (judge.relevance(item.question, resp.answer) - 1) / 4
            )
        except JudgeError as exc:
            errors.append(f"judge relevance: {exc}")
            m["answer_relevance"] = None
    m["hallucinated"] = None if m["faithfulness"] is None else float(bool(unsupported))
    m["citation_correctness"] = lexical.citation_correctness(resp.answer, resp.contexts)
    return ItemResult(
        id=item.id, question=item.question, answer=resp.answer, contexts=resp.contexts,
        abstained=abstained, metrics=m, latency_s=latency, unsupported_claims=unsupported,
        error="; ".join(errors) or None,
    )  # fmt: skip


def _col(results: list[ItemResult], key: str) -> list[float]:
    return [v for r in results if (v := r.metrics.get(key)) is not None]


def aggregate(results: list[ItemResult]) -> dict[str, float | None]:
    lat = [r.latency_s for r in results if r.latency_s is not None]
    costs = _col(results, "cost_usd")
    return {
        "context_precision": mean(_col(results, "context_precision")),
        "context_recall": mean(_col(results, "context_recall")),
        "faithfulness": mean(_col(results, "faithfulness")),
        "hallucination_rate": mean(_col(results, "hallucinated")),
        "answer_relevance": mean(_col(results, "answer_relevance")),
        "citation_correctness": mean(_col(results, "citation_correctness")),
        "abstention_accuracy": mean(_col(results, "abstention_correct")),
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "cost_usd": sum(costs) if costs else None,
        "error_rate": sum(1 for r in results if r.error) / len(results) if results else None,
    }
