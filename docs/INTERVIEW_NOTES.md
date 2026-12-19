# Interview notes: rag-eval-harness

## 10 likely questions

1. **Why build an eval harness?** RAG quality is usually judged by eye. This gives repeatable numbers, a CI gate, and A/B comparisons that say when a difference is just noise.
2. **How do you measure faithfulness without an LLM?** Split the answer into sentences; for each, take the two best BM25-ranked context sentences and require >= 70% of its content tokens (and every number) to appear there. It is a proxy: it misses dropped negations ("has a backup battery" vs "no backup battery"), which my calibration set shows.
3. **How does the LLM judge avoid bad output?** JSON Schema validation on every reply, retry with the validation error fed back, then mark the item failed. Untrusted text is passed as JSON data, not spliced into instructions.
4. **What biases did you handle?** Position bias: pairwise order is randomised and `--both-orders` converts disagreement into a tie. Verbosity bias: the prompt says not to reward length and the tool warns if the longer answer wins >75% of decided pairs. I did not eliminate either bias; I mitigate and detect.
5. **What is Cohen's kappa and why use it?** Agreement corrected for chance: (observed - expected) / (1 - expected). With imbalanced labels raw accuracy flatters a judge that always says "faithful". I also bootstrap its interval; with 30 items my lexical faithfulness kappa is 0.37 with CI [0.12, 0.66].
6. **How does the A/B comparison work?** Paired bootstrap: resample question indices with replacement 5000 times, compute the mean per-item difference each time, take the 2.5th/97.5th percentiles. If 0 is inside, it prints "difference not significant".
7. **What did the chunk-size experiment show?** 30-word vs 120-word chunks were not distinguishable on 30 questions (all CIs include 0 except a latency difference that is practically meaningless). I do not claim chunk size is irrelevant; the sample and toy generator are too small.
8. **How do you match retrieved chunks to gold passages when chunk sizes differ?** Symmetric token-overlap: a chunk is a hit if it covers >= 60% of a gold passage or is >= 60% covered by one.
9. **How would the regression gate be used?** `rag-eval run ... --fail-under faithfulness=0.9 --fail-over hallucination_rate=0.05` returns exit code 2 on violation, and an `n/a` metric also fails so silence is not success.
10. **What is untested?** The Anthropic/OpenAI providers have never hit a live API (sandbox network limits); only stub-SDK unit tests and type checks. No real judge has been calibrated.

## 5 things you must understand before listing it on your CV

1. The lexical metrics are *proxies*, and you must be able to give two examples where they fail (negation drop, swapped numbers that both appear in the source) and say why LLM-judge mode exists.
2. Why kappa and a bootstrap CI beat raw accuracy/mean, and what "difference not significant" does and does not mean (not "no difference").
3. Where the guard rails are in `judge.py` (`JudgeClient.ask`, `pairwise`) and what they do not protect against (a consistently wrong judge; sophisticated prompt injection).
4. The honesty caveats: calibration labels are mine, n=30, adversarial; the toy RAG's abstention threshold was tuned on the eval set; real-provider code is untested.
5. How to extend it: write an adapter, add a provider (`complete()`), add a metric (item key + aggregate + compare entry). Be ready to do one live.
