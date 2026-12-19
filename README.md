# rag-eval-harness

A CLI and Python library that evaluates **any** RAG system through a thin adapter, then tells you whether a change made it better, worse, or whether you simply cannot tell.

Why it exists: RAG demos are judged by eyeballing a few answers. This harness turns that into numbers you can gate in CI, with confidence intervals so a 2-point wobble on 30 questions is not mistaken for progress, and with a calibration step so you do not trust an LLM judge before checking it against human labels.

## What it measures

| Metric | Offline (lexical) definition | Judge mode |
|---|---|---|
| Context precision / recall | Retrieved contexts vs labelled gold passages, symmetric token overlap >= 0.6 (so different chunk sizes still match) | same (not judged) |
| Faithfulness | Share of answer sentences supported by the best two BM25-ranked context sentences (>= 70% content-token coverage, and every number must appear) | LLM lists atomic claims and marks each supported or not |
| Hallucination rate | Share of answers containing at least one unsupported claim | same, from judge claims |
| Answer relevance | Token F1 vs `reference_answer`, else question-term coverage | LLM score 1-5, rescaled to 0-1 |
| Citation correctness | Share of `[n]` markers whose sentence is supported by context `n` | same (lexical) |
| Abstention accuracy | Did the system refuse exactly when `should_abstain` is true (phrase-based detector: the answer's leading sentence must be a refusal; "X is not covered..." is a claim, not a refusal) | same |
| Latency p50 / p95 | `perf_counter` around each adapter call | same |
| Cost estimate | Pluggable hook `RagResponse -> USD`; default uses reported token usage or ~4 chars/token | same |

## Architecture

```mermaid
flowchart LR
  DS[dataset.jsonl<br/>+ JSON Schema] --> R[runner]
  A1[HTTP adapter] --> R
  A2[Python callable adapter] --> R
  R --> L[lexical metrics<br/>offline, deterministic]
  R --> J[JudgeClient<br/>schema + retries]
  J --> P{Provider}
  P --> F[Fake offline]
  P --> AN[Anthropic*]
  P --> OA[OpenAI*]
  R --> RES[results.json]
  RES --> CMP[compare<br/>paired bootstrap CI]
  RES --> GATE[gate<br/>--fail-under / --fail-over]
  RES --> REP[Markdown + HTML report]
  CAL[calibration.jsonl<br/>30 human labels] --> K[calibrate<br/>Cohen's kappa]
  J --> K
```
\* untested in CI, needs an API key (see below).

## Quickstart (fully offline)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt && pip install --no-deps -e .
./demo.sh                         # evaluates the toy BM25 RAG at two chunk sizes and compares them
open out/reports/small_chunks_vs_large_chunks.html
```

Evaluate your own system:

```bash
# HTTP: POST {"question": "..."} -> {"answer": "...", "contexts": ["...", ...]}
rag-eval run --dataset my.jsonl --http http://localhost:8000/query --name v1 --out out/v1.json
# Python callable: def answer(question: str) -> {"answer": str, "contexts": list[str]}
rag-eval run --dataset my.jsonl --callable mypkg.rag:answer --python-path . --name v1 --out out/v1.json
```

The callable adapter imports and runs your module (like `python -m`); only point it at code you trust. `--help` and a stderr notice say so. `--python-path` is *appended* to `sys.path` (never prepended), so it cannot shadow stdlib modules.

### Commands

| Command | Purpose |
|---|---|
| `validate DATASET` / `schema` | Validate a JSONL file / print the JSON Schema |
| `run` | Evaluate a system; `--mode judge` uses the configured provider; `--report-dir` writes MD+HTML |
| `gate RESULTS` | Apply thresholds to a saved run. Every run/report carries `n_failed` and `n_scored` (items whose adapter call failed are excluded from the quality averages; an item whose judge call failed keeps its non-judged metrics and only misses the judged one), and any gate also checks `failure_rate <= --max-failure-rate` (default **0**), so a run that dropped items cannot PASS. `--fail-under metric=min` (higher-better), `--fail-over metric=max` (lower-better). Exit code **2** on failure; a missing (`n/a`) metric fails |
| `compare A B` | Paired bootstrap per metric; prints `difference not significant` when the 95% CI spans 0. `--pairwise [--both-orders]` adds a judge head-to-head |
| `report RESULTS` | Render Markdown + HTML |
| `calibrate` | Judge-or-lexical vs human labels: agreement and Cohen's kappa with bootstrap CI |

### Dataset format (JSONL, see `rag-eval schema`)

```json
{"id": "q01", "question": "How many devices can the Aurora Hub pair?", "relevant_passages": ["The Hub supports up to 64 paired devices at the same time."], "reference_answer": "64.", "tags": ["spec"]}
{"id": "a01", "question": "How much does the Hub cost?", "should_abstain": true}
```
Answerable items need at least one verbatim gold passage; `should_abstain` items must have none. Files are capped (5 MB / 5000 items by default).

## Configuration (env prefix `RAG_EVAL_`)

`./.env` is **not** read implicitly (a CI checkout may be untrusted). Use `rag-eval --env-file PATH <command>` or set `RAG_EVAL_LOAD_DOTENV=1` to load `./.env`.

| Variable | Default | Meaning |
|---|---|---|
| `JUDGE_PROVIDER` | `fake` | `fake`, `anthropic`, `openai` |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | unset | needed for the real providers |
| `JUDGE_MODEL` | provider default | override the judge model |
| `JUDGE_MAX_RETRIES` | 2 | re-asks when judge output is invalid |
| `HTTP_TIMEOUT_S`, `HTTP_MAX_RESPONSE_BYTES`, `HTTP_BEARER_TOKEN` | 30, 2 MB, unset | HTTP adapter. The token is refused over plain `http://` unless the host is loopback (`localhost`, `127.0.0.0/8`, `::1`) or `run --allow-insecure-http` is given |
| `HTTP_DEADLINE_S` | 60 | total wall-clock cap per HTTP request (httpx timeouts are per operation, so a slow-drip endpoint could otherwise stall a run). Checked as body chunks arrive; a server that never sends a header byte is still bounded only by `HTTP_TIMEOUT_S` |
| `RUN_DEADLINE_S` | unset | optional budget for a whole run, checked between items (one hung callable/judge call can still outlast it); items not started in time are recorded as failed |
| `LOAD_DOTENV` | unset | set to `1` to load `./.env` (otherwise only `--env-file`) |
| `PRICE_IN_PER_1K`, `PRICE_OUT_PER_1K` | 0 | cost estimate prices (USD) |
| `SEED` | 0 | bootstrap and pairwise-order seed |
| `LOG_LEVEL` | WARNING | JSON logs on stderr |

## LLM-judge mode and its guard rails

- **Structured output:** every judge reply must be a JSON object that passes a JSON Schema; on failure the validation error is fed back and the call retried (default 2 retries), then the item is marked failed (counted in `error_rate`), never silently scored.
- **Prompt injection:** the answer and contexts are untrusted. They are JSON-encoded as data inside `INPUT_JSON`, and the system prompt tells the judge to ignore instructions found there. This reduces, not eliminates, the risk. `tests/test_judge_injection.py` proves, offline, that adversarial answers/contexts stay inside one JSON string (instructions byte-identical to the benign prompt) and that off-schema replies (extra keys, wrong types, out-of-range scores, prose, multiple objects) are rejected; it cannot prove that a real LLM resists injection.
- **Position bias:** pairwise comparisons present the two answers in a seeded-random order and map the verdict back; `--both-orders` judges twice swapped and turns disagreement into a tie.
- **Verbosity bias:** the prompt tells the judge not to reward length, and `compare --pairwise` warns when the longer answer wins more than 75% of decided pairs.
- **Calibration before trust:** see below.

**Real providers are UNTESTED here.** `AnthropicProvider` (`messages.create`) and `OpenAIProvider` (`chat.completions.create`, JSON mode) are written against the documented SDKs and checked only with stub SDK modules in unit tests and by mypy against the installed SDK types. This sandbox cannot reach the API hosts. Default model names (`claude-sonnet-5-5`, `gpt-4o-mini`) are guesses you can override with `RAG_EVAL_JUDGE_MODEL`.
The `fake` provider re-uses the lexical logic, so its numbers say **nothing** about real LLM judges; it exists to exercise the plumbing offline.

## Calibration (judge vs human)

`data/calibration.jsonl` holds 30 (question, contexts, answer) items I labelled by hand for two binary properties: *faithful* (every claim supported) and *relevant* (directly and fully answers the question). It deliberately contains tricky negatives (swapped digits, dropped negation, a single invented word, retrieval of the wrong product's warranty), correct and needless refusals, and unanswerable questions. Run:

```bash
rag-eval calibrate --rater lexical        # offline baseline
RAG_EVAL_JUDGE_PROVIDER=anthropic RAG_EVAL_ANTHROPIC_API_KEY=... rag-eval calibrate --rater judge
```

Measured here (offline), 30 items, kappa with 95% bootstrap interval:

| Rater | Property | Agreement | Cohen's kappa | 95% CI |
|---|---|---|---|---|
| lexical baseline | faithful | 0.70 | 0.37 | [0.12, 0.66] |
| lexical baseline | relevant | 0.70 | 0.21 | [-0.15, 0.59] |
| fake judge (test double) | faithful | 0.70 | 0.37 | [0.12, 0.66] |

How to read it: the lexical baseline has only fair agreement with me, and it is *meant* to look weak on this set because half the negatives were written to defeat token overlap (it accepts "has a backup battery", "free plan keeps 90 days", "sells anonymised data"). The set is adversarial, so these kappas are pessimistic for ordinary traffic. The labels are one person's (mine), not inter-annotator, and n=30 gives intervals this wide. **No real LLM judge has been calibrated here.** Re-run `calibrate` whenever you change judge model or prompt, and only trust judge numbers if kappa is acceptable for you.

## Measured demo: chunk size on the toy RAG

`examples/toy_rag/` is a BM25-only RAG over a 10-document fictional product corpus (own-written). It packs sentences into chunks, retrieves top 3, and answers with the single best sentence plus a `[n]` citation, abstaining when the best chunk covers too little question IDF-weight. Two configs: ~30-word chunks vs ~120-word chunks. Run on `data/mini_dataset.jsonl` (20 answerable + 10 should-abstain), lexical mode, via `./demo.sh`:

| Metric | 30-word | 120-word | diff (B-A) | 95% paired-bootstrap CI | verdict |
|---|---|---|---|---|---|
| Context precision | 0.475 | 0.517 | +0.042 | [-0.067, +0.167] | difference not significant |
| Context recall | 1.000 | 1.000 | 0 | [0, 0] | difference not significant |
| Faithfulness | 1.000 | 1.000 | 0 | [0, 0] | difference not significant |
| Answer relevance | 0.736 | 0.736 | 0 | [0, 0] | difference not significant |
| Citation correctness | 1.000 | 1.000 | 0 | [0, 0] | difference not significant |
| Abstention accuracy | 0.933 | 0.833 | -0.100 | [-0.200, 0] | difference not significant |
| Latency (mean) | 0.22 ms | 0.25 ms | +0.03 ms | [-0.02, +0.06] ms | difference not significant (timing is noisy; an earlier run showed an excluded-0 CI) |

**Honest reading:** on this dataset the two chunk sizes are indistinguishable. Do not conclude "chunk size does not matter": 30 questions, one corpus and an extractive generator can only detect large effects, and the CIs above are wide (abstention accuracy: a 10-point drop whose interval still touches 0). Other caveats:

- Faithfulness 1.0 / hallucination 0 are close to guaranteed because the toy generator copies a sentence from its own contexts. It shows the pipeline works, not that the metric is discriminating (the unit tests and calibration set test that).
- Context precision is capped near 0.33-0.5 because top-3 retrieval has one gold sentence per question.
- Faithfulness does not catch an answer that is supported but irrelevant (e.g. the "no phone support" sentence offered for "How much does the Hub cost?"); abstention accuracy does, and that is where the errors live (30-word: a01, a05 answered instead of refusing. 120-word: a01, a02, a05, a09, a10 answered instead of refusing).
- **The toy's abstention rule was developed on this dataset.** I swept the coverage threshold (0.3-0.6) and added a few generic stopwords after seeing over-refusal, then fixed 0.5. Abstention numbers are therefore in-sample, not a held-out estimate.
- Latency of an in-process toy says nothing about real systems.

## Tests, lint, security

```bash
pytest --cov=rag_eval          # 169 tests, 98% line coverage of src/rag_eval (measured)
ruff check . && ruff format --check .
mypy src                       # strict
bandit -r src -q               # clean (3 low-severity random-for-bootstrap findings are annotated nosec)
pip-audit -r requirements.txt  # no known vulnerabilities at time of run
```
CI (`.github/workflows/ci.yml`) runs these plus an offline regression gate on the demo.
Docker: `Dockerfile` (non-root, slim, healthcheck) and `docker-compose.yml` (toy RAG + evaluator over HTTP); the base image is pinned by digest (`python:3.13-slim@sha256:608ead88...`, resolved 2026-12-19 from the Docker Hub registry; refresh it deliberately when updating Python).

Compose writes results to a **named volume** (`eval-out`), not a `./out` bind mount: a bind mount is created root-owned by the Docker daemon while the container runs as uid 10001, so the evaluator could not write. Copy results out with `docker compose cp eval:/app/out ./out` while the stopped `eval` container still exists (before `docker compose down`; `down -v` deletes the volume). If you prefer a bind mount, run `mkdir -p out && sudo chown 10001 out` first.

**UNVERIFIED:** this sandbox has the Docker CLI but no Docker daemon, so the image build and `docker compose up` were not run here; only `docker compose config` (syntax) and the registry digest lookup were checked.

## Limitations

- Lexical metrics are proxies: they miss paraphrased contradictions, dropped negations and synonyms, and over-flag correct paraphrases with different wording. Use judge mode for real decisions and calibrate it.
- Context matching needs *verbatim-ish* gold passages; if your chunks rewrite the source text, matching degrades.
- Abstention detection is phrase-based (an unusual refusal wording is missed; see calibration item c30).
- Bootstrap resamples items from one dataset: it captures sampling noise, not dataset bias or judge noise. Metrics with `n/a` items use fewer paired items (shown as `n`).
- Citation check only understands `[n]` markers.
- Only binary human labels; one annotator; English only.
- Real-provider code has never run against a live API.

## What I would do next

1. Run `calibrate` against a real judge model and publish the kappa; tune prompts only on a split separate from the test labels.
2. Grow the labelled set to a few hundred items from real traffic with two annotators and report inter-annotator kappa.
3. Add an NLI-model faithfulness mode (e.g. a small cross-encoder) as a middle tier between lexical and LLM judge.
4. Add judge response caching keyed by (prompt hash, model) to make re-runs free and CI deterministic.
5. Concurrency for the HTTP adapter and p95 under load (currently sequential, so latency is single-request latency).

## Layout

`src/rag_eval/` library (`adapters`, `dataset`, `metrics/lexical`, `judge`, `runner`, `compare`, `gate`, `calibrate`, `report`, `cli`) - `examples/toy_rag/` demo system - `data/` mini dataset + calibration set - `docs/DECISIONS.md`, `docs/INTERVIEW_NOTES.md`.
