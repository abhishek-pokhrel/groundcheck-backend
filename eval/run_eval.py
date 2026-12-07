"""Run the RAGTruth evaluation locally: baselines vs GroundCheck.

  python -m eval.run_eval --limit 50          # quick check (first 50 dev + 50 test answers)
  python -m eval.run_eval                     # full dev (756) + test (900); slow the first time

Method: features are computed once and cached (eval/data/features_*.jsonl, safe to interrupt and
resume). Thresholds are tuned on DEV only; TEST is scored once with those choices.
"""

import argparse
import csv
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

from app.pipeline.chunking import MAX_WORDS, MIN_WORDS
from app.pipeline.report import SUPPORT_MAX_RISK
from eval.features import compute_all
from eval.metrics import Scores, percentile, prf
from eval.systems import (
    embedding_system,
    entailment_only_system,
    groundcheck_system,
    overlap_system,
)

HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]
TOP_KS = (1, 3, 5)
ENTAIL = (0.3, 0.4, 0.5, 0.6, 0.7)
RISKS = (0.06, 0.09, 0.115, 0.14, 0.2)  # support-score cut-off (SPEC section 6, rule 3)
ENTAIL_ONLY = (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5)
DEFAULT = (3, 0.5)  # SPEC: top_k = 3, ENTAIL_THRESHOLD = 0.5
DEFAULT_RISK = SUPPORT_MAX_RISK

Predict = Callable[[dict], list[bool]]


def evaluate(rows: list[dict], feats: dict[str, dict], predict: Predict) -> dict[str, Scores]:
    """Sentence-level and answer-level scores. An answer is predicted hallucinated if any of
    its sentences is."""
    s_true: list[bool] = []
    s_pred: list[bool] = []
    a_true: list[bool] = []
    a_pred: list[bool] = []
    for row in rows:
        preds = predict(feats[row["id"]])
        s_true += [s["hallucinated"] for s in row["sentences"]]
        s_pred += preds
        a_true.append(row["hallucinated"])
        a_pred.append(any(preds))
    return {"sentence": prf(s_true, s_pred), "answer": prf(a_true, a_pred)}


def best(candidates: dict[object, Predict], rows: list[dict], feats: dict[str, dict]) -> object:
    """Parameter with the highest sentence-level F1 (ties -> the first one listed)."""
    scored = {k: evaluate(rows, feats, p)["sentence"].f1 for k, p in candidates.items()}
    return max(scored, key=lambda k: scored[k])


def read_rows(split: str, limit: int | None) -> list[dict]:
    path = DATA / "ragtruth_qa.jsonl"
    if not path.exists():
        sys.exit("Run `python -m eval.prepare_ragtruth --download` first.")
    with path.open(encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["split"] == split]
    return rows[:limit] if limit else rows


def seconds(feats: dict[str, dict], key: Callable[[dict], float]) -> tuple[float, float]:
    values = [key(f) for f in feats.values()]
    return statistics.mean(values), percentile(values, 95)


def measure_production(rows: list[dict], embedder, nli, n: int) -> tuple[float, float]:
    """Wall-clock seconds per answer through the real app pipeline (top_k = 3, chunks embedded
    on the fly), after one warm-up call."""
    from app.pipeline.chunking import chunk_pages
    from app.pipeline.run import check
    from eval.features import pages_from_passages

    sample = rows[:n]
    if not sample:
        return 0.0, 0.0
    first = sample[0]
    check(first["answer"], chunk_pages(pages_from_passages(first["passages"])), 3, embedder, nli)
    times = []
    for row in sample:
        t = time.perf_counter()
        check(row["answer"], chunk_pages(pages_from_passages(row["passages"])), 3, embedder, nli)
        times.append(time.perf_counter() - t)
    return statistics.mean(times), percentile(times, 95)


def fmt(s: Scores) -> str:
    return f"{s.precision:.3f} / {s.recall:.3f} / {s.f1:.3f}"


def run(
    limit: int | None,
    time_n: int,
    embedder=None,
    nli=None,
    out: Path = RESULTS,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    dev_only: bool = False,
) -> str:
    if embedder is None:
        from app.pipeline.models import get_embedder, get_nli

        embedder, nli = get_embedder(), get_nli()
    out.mkdir(parents=True, exist_ok=True)

    def progress(name: str):
        return lambda n, total: print(f"\r{name}: {n}/{total}", end="", flush=True)

    from app.config import get_settings

    nli_name = get_settings().nli_model
    tag = "" if (min_words, max_words) == (MIN_WORDS, MAX_WORDS) else f"_{min_words}_{max_words}"
    if nli_name != "cross-encoder/nli-deberta-v3-small":
        tag += "_" + nli_name.split("/")[-1]  # never mix cached numbers from different models
    dev = read_rows("dev", limit)
    f_dev = compute_all(
        dev, embedder, nli, DATA / f"features_dev{tag}.jsonl", progress("dev"), min_words, max_words
    )
    print()
    if dev_only:
        return _dev_summary(dev, f_dev, f"chunks {min_words}-{max_words} words")
    test = read_rows("test", limit)
    f_test = compute_all(
        test,
        embedder,
        nli,
        DATA / f"features_test{tag}.jsonl",
        progress("test"),
        min_words,
        max_words,
    )
    print()

    # ---- DEV: sweeps ----
    sweep = []
    cands_a = {t: (lambda f, t=t: overlap_system(f, t)) for t in THRESHOLDS}
    cands_b = {t: (lambda f, t=t: embedding_system(f, t)) for t in THRESHOLDS}
    cands_g = {
        (k, e, r): (lambda f, k=k, e=e, r=r: groundcheck_system(f, k, e, max_risk=r))
        for k in TOP_KS
        for e in ENTAIL
        for r in RISKS
    }
    cands_old = {
        (k, e): (lambda f, k=k, e=e: groundcheck_system(f, k, e, word_rules=False))
        for k in TOP_KS
        for e in ENTAIL
    }
    cands_e = {
        (k, t): (lambda f, k=k, t=t: entailment_only_system(f, k, t))
        for k in TOP_KS
        for t in ENTAIL_ONLY
    }
    for system, cands in (
        ("overlap", cands_a),
        ("embedding", cands_b),
        ("groundcheck_old_rule", cands_old),
        ("groundcheck", cands_g),
        ("entailment_only", cands_e),
    ):
        for param, predict in cands.items():
            sc = evaluate(dev, f_dev, predict)
            sweep.append({"system": system, "param": param, **_flat(sc)})
    _write_csv(out / "dev_sweep.csv", sweep)
    thr_a = best(cands_a, dev, f_dev)
    thr_b = best(cands_b, dev, f_dev)
    k_g, e_g, r_g = best(cands_g, dev, f_dev)
    k_e, t_e = best(cands_e, dev, f_dev)

    # ---- TEST: scored once ----
    runs = [
        (f"A. Word overlap (threshold {thr_a})", "overlap", lambda f: overlap_system(f, thr_a)),
        (
            f"B. Embedding similarity (threshold {thr_b})",
            "embedding",
            lambda f: embedding_system(f, thr_b),
        ),
        (
            f"GroundCheck, OLD rule: NLI only (k={DEFAULT[0]}, entail {DEFAULT[1]})",
            "gc_old",
            lambda f: groundcheck_system(f, *DEFAULT, word_rules=False),
        ),
        (
            f"GroundCheck, NEW rule, spec defaults (k={DEFAULT[0]}, entail {DEFAULT[1]}, "
            f"risk {DEFAULT_RISK})",
            "gc_default",
            lambda f: groundcheck_system(f, *DEFAULT, max_risk=DEFAULT_RISK),
        ),
        (
            f"GroundCheck, NEW rule, tuned on dev (k={k_g}, entail {e_g}, risk {r_g})",
            "gc_tuned",
            lambda f: groundcheck_system(f, k_g, e_g, max_risk=r_g),
        ),
        (
            f"GroundCheck, entailment only (extra; k={k_e}, below {t_e})",
            "gc_entail",
            lambda f: entailment_only_system(f, k_e, t_e),
        ),
    ]
    gc_mean, gc_p95 = measure_production(test, embedder, nli, time_n) if time_n else (0.0, 0.0)
    timing = {
        "overlap": seconds(f_test, lambda f: f["t_overlap"]),
        "embedding": seconds(f_test, lambda f: f["t_embed"]),
        "gc_old": (gc_mean, gc_p95),
        "gc_default": (gc_mean, gc_p95),
        "gc_tuned": (gc_mean, gc_p95),
        "gc_entail": (gc_mean, gc_p95),
    }
    table, csv_rows = [], []
    for name, key, predict in runs:
        sc = evaluate(test, f_test, predict)
        mean_s, p95_s = timing[key]
        csv_rows.append({"system": name, **_flat(sc), "mean_s": mean_s, "p95_s": p95_s})
        t = f"{mean_s:.2f} / {p95_s:.2f}" if mean_s else "n/a"
        table.append(f"| {name} | {fmt(sc['answer'])} | {fmt(sc['sentence'])} | {t} |")
    _write_csv(out / "test_results.csv", csv_rows)

    n_ans = len(test)
    n_sent = sum(len(r["sentences"]) for r in test)
    md = "\n".join(
        [
            "# RAGTruth evaluation (QA task)",
            "",
            f"Test split: {n_ans} answers, {n_sent} sentences. Thresholds tuned on a dev split of "
            f"{len(dev)} answers (held out by source, never the test split). Positive class = "
            "hallucinated. Cells show precision / recall / F1.",
            "",
            "| System | Answer level (P / R / F1) | Sentence level (P / R / F1) "
            "| Seconds per answer (mean / p95) |",
            "|---|---|---|---|",
            *table,
            "",
            "Timing: baselines are the time of their own work per answer on this machine; "
            "GroundCheck is the real app pipeline at top_k = 3 on "
            f"{min(time_n, n_ans)} test answers after a warm-up call"
            + ("." if time_n else " (not measured: pass --time-n)."),
            "",
            "Sweeps on dev are in `dev_sweep.csv` (top_k in 1, 3, 5; entail threshold 0.3 to 0.7). "
            "GroundCheck calls a sentence hallucinated when it is contradicted or not_found, "
            "so the contradiction threshold does not change that decision and is not swept. "
            "The 'entailment only' row is an extra variant (not the production rule) that ignores "
            "contradiction.",
            "",
            f"NLI model: {nli_name}. Chunks: {min_words} to {max_words} words.",
            "",
        ]
    )
    (out / "results.md").write_text(md, encoding="utf-8")
    return md


def _dev_summary(dev: list[dict], feats: dict[str, dict], title: str) -> str:
    """Dev-only comparison line: best GroundCheck setting, and the spec default."""
    cands = {
        (k, e, r): (lambda f, k=k, e=e, r=r: groundcheck_system(f, k, e, max_risk=r))
        for k in TOP_KS
        for e in ENTAIL
        for r in RISKS
    }
    top = best(cands, dev, feats)
    sc = evaluate(dev, feats, cands[top])
    d = evaluate(dev, feats, cands[(*DEFAULT, DEFAULT_RISK)])
    old = evaluate(dev, feats, lambda f: groundcheck_system(f, *DEFAULT, word_rules=False))
    flagged = sum(
        sum(groundcheck_system(feats[r["id"]], *DEFAULT, max_risk=DEFAULT_RISK)) for r in dev
    ) / max(1, sum(len(r["sentences"]) for r in dev))
    return (
        f"{title}: OLD rule {fmt(old['sentence'])} | NEW default sentence P/R/F1 "
        f"{fmt(d['sentence'])} | best {top} {fmt(sc['sentence'])} "
        f"| answer F1 at best {sc['answer'].f1:.3f} | sentences flagged at default {flagged:.0%}"
    )


def _flat(sc: dict[str, Scores]) -> dict[str, float]:
    row: dict[str, float] = {}
    for level, s in sc.items():
        row |= {
            f"{level}_precision": round(s.precision, 4),
            f"{level}_recall": round(s.recall, 4),
            f"{level}_f1": round(s.f1, 4),
        }
    return row


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N answers per split"
    )
    parser.add_argument("--time-n", type=int, default=50, help="answers used to time the pipeline")
    parser.add_argument("--min-words", type=int, default=MIN_WORDS, help="chunk size, lower bound")
    parser.add_argument("--max-words", type=int, default=MAX_WORDS, help="chunk size, upper bound")
    parser.add_argument("--out", type=Path, default=RESULTS, help="results folder")
    parser.add_argument("--dev-only", action="store_true", help="compare settings on dev only")
    args = parser.parse_args()
    print(
        run(
            args.limit,
            args.time_n,
            min_words=args.min_words,
            max_words=args.max_words,
            dev_only=args.dev_only,
            out=args.out,
        )
    )


if __name__ == "__main__":
    main()
