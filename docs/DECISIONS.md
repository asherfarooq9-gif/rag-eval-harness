# Design decisions (plain language)

**1. Two metric modes, same names.** Lexical metrics run offline and are deterministic, so a CI gate on them never flakes and costs nothing. Judge metrics are closer to what a human means but are noisy, slow and paid. Both write the same keys (`faithfulness`, ...), so `compare`, `gate` and reports work unchanged; `meta.mode` records which was used. Trade-off: lexical numbers are proxies, which is why the README says so and `calibrate` measures how weak.

**2. Adapter = one function.** Anything that can map a question to `{answer, contexts}` can be evaluated. I chose this over per-framework integrations (LangChain, LlamaIndex) because those APIs change monthly and an HTTP/callable shim covers all of them. Trade-off: I cannot see retrieval scores or intermediate steps.

**3. Gold passages are text, not IDs.** Chunk size changes chunk IDs, so ID-based labels would make the chunk-size comparison impossible. Matching is symmetric token overlap (>= 0.6) so a big chunk containing the gold sentence and a small chunk inside it both count. Trade-off: heuristic threshold, and labels must be near-verbatim.

**4. Paired bootstrap for A/B.** Both systems answer the same questions, so I resample *items* and compare per-item differences. That removes question difficulty from the noise and gives a CI without distributional assumptions. If the CI contains 0 the tool says "difference not significant" instead of showing two bare means. Trade-off: it only captures sampling noise over one dataset; with 30 items most real differences will be "not significant", which is the honest answer.

**5. Judge guard rails live in one class.** `JudgeClient` owns schema validation, retries with the validation error fed back, and pairwise randomisation. Providers only implement `complete(system, user) -> str`, so adding a provider is ~15 lines and the guards cannot be forgotten. Trade-off: JSON-in-text parsing rather than each vendor's native structured-output feature (less efficient, but identical behaviour across vendors and easy to fake in tests).

**6. Failed judge calls are errors, not zeros.** A judge outage must not look like "faithfulness 0" or "1". The item gets `error`, the metric is `None`, `error_rate` rises, and the gate fails on `n/a`. Trade-off: gates can fail for infrastructure reasons; that is deliberate.

**7. Untrusted text is data.** Answers and contexts go into the judge prompt as a JSON-encoded value and the system prompt says to ignore instructions inside it. It reduces prompt injection, it does not make it impossible, and the README says so.

**8. Calibration is a first-class command.** Agreement alone is misleading when one label dominates, so I report Cohen's kappa plus a bootstrap CI. With 30 items the CI is wide, and showing it prevents over-reading a single number. The calibration set is adversarial on purpose; kappas on it are pessimistic.

**9. Fake provider reuses lexical logic.** It lets tests and the demo run the whole judge code path offline. The cost is that its "agreement" is not evidence about any real LLM; documented everywhere it appears.

**10. Honest toy RAG.** The demo system is extractive so it can run offline, which makes faithfulness trivially high. I left that visible instead of hiding it, and disclosed that the abstention threshold was tuned on the same 30 questions.

**11. Standard library HTTP server for the demo; httpx for the client.** No extra web framework for a demo. The client refuses redirects, caps response size and validates the schema because the system under test is not trusted.
