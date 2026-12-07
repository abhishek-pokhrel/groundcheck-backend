# RAGTruth evaluation (QA task)

Test split: 900 answers, 5001 sentences. Thresholds tuned on a dev split of 756 answers (held out by source, never the test split). Positive class = hallucinated. Cells show precision / recall / F1.

| System | Answer level (P / R / F1) | Sentence level (P / R / F1) | Seconds per answer (mean / p95) |
|---|---|---|---|
| A. Word overlap (threshold 0.35) | 0.275 / 0.900 / 0.422 | 0.204 / 0.701 / 0.316 | 0.00 / 0.00 |
| B. Embedding similarity (threshold 0.7) | 0.204 / 0.800 / 0.325 | 0.131 / 0.581 / 0.214 | 0.02 / 0.03 |
| GroundCheck, OLD rule: NLI only (k=3, entail 0.5) | 0.183 / 0.994 / 0.308 | 0.104 / 0.890 / 0.185 | 0.12 / 0.20 |
| GroundCheck, NEW rule, spec defaults (k=3, entail 0.5, risk 0.09) | 0.189 / 0.981 / 0.317 | 0.119 / 0.875 / 0.209 | 0.12 / 0.20 |
| GroundCheck, NEW rule, tuned on dev (k=5, entail 0.5, risk 0.14) | 0.216 / 0.969 / 0.353 | 0.134 / 0.747 / 0.228 | 0.12 / 0.20 |
| GroundCheck, entailment only (extra; k=5, below 0.01) | 0.199 / 0.944 / 0.329 | 0.123 / 0.663 / 0.208 | 0.12 / 0.20 |

Timing: baselines are the time of their own work per answer on this machine; GroundCheck is the real app pipeline at top_k = 3 on 100 test answers after a warm-up call.

Sweeps on dev are in `dev_sweep.csv` (top_k in 1, 3, 5; entail threshold 0.3 to 0.7). GroundCheck calls a sentence hallucinated when it is contradicted or not_found, so the contradiction threshold does not change that decision and is not swept. The 'entailment only' row is an extra variant (not the production rule) that ignores contradiction.

NLI model: cross-encoder/nli-deberta-v3-small. Chunks: 10 to 25 words.
