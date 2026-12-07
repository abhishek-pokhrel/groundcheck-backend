"""Fit the support score constants (SPEC section 6, rule 3) on the RAGTruth DEV split.

  python -m eval.fit_support   # reads eval/data/features_dev*.jsonl for the configured NLI model

Logistic regression of "sentence is hallucinated" on the best entailment and the best guarded
word overlap over the top-3 passages. Prints the constants to paste into
app/pipeline/report.py, and a 5-fold cross-validated score (folds grouped by source, so one
source never sits in both train and test). The cut-off SUPPORT_MAX_RISK is chosen for about 80%
hallucination recall on dev.
"""

import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from app.config import get_settings
from eval.metrics import prf
from eval.run_eval import DATA, read_rows


def load(path):
    dev = read_rows("dev", None)
    feats = {d["id"]: d for d in map(json.loads, path.open(encoding="utf-8"))}
    X, y, g = [], [], []
    for row in dev:
        for s, x in zip(row["sentences"], feats[row["id"]]["sentences"], strict=True):
            ev = x["ev"][:3]
            X.append(
                [max((e["e"] for e in ev), default=0.0), max((e["os"] for e in ev), default=0.0)]
            )
            y.append(s["hallucinated"])
            g.append(row["source_id"])
    return np.array(X), np.array(y), np.array(g)


def threshold_for_recall(y, p, target):
    ok = [t for t in np.arange(0.02, 0.9, 0.005) if prf(list(y), list(p >= t)).recall >= target]
    return max(ok) if ok else 0.02


def main(target_recall: float = 0.8) -> None:
    name = get_settings().nli_model.split("/")[-1]
    default = "features_dev.jsonl" if "small" in name else f"features_dev_{name}.jsonl"
    X, y, g = load(DATA / default)
    p = np.zeros(len(y))
    for train, test in GroupKFold(5).split(X, y, g):
        p[test] = (
            LogisticRegression(max_iter=2000).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        )
    t_cv = threshold_for_recall(y, p, target_recall)
    s = prf(list(y), list(p >= t_cv))
    print(
        f"5-fold CV at recall >= {target_recall}: "
        f"P/R/F1 {s.precision:.3f}/{s.recall:.3f}/{s.f1:.3f}, "
        f"flagged {(p >= t_cv).mean():.0%}, cut-off {t_cv:.3f}"
    )
    m = LogisticRegression(max_iter=2000).fit(X, y)
    print(f"SUPPORT_INTERCEPT = {m.intercept_[0]:.3f}")
    print(f"SUPPORT_W_ENTAIL = {m.coef_[0][0]:.3f}")
    print(f"SUPPORT_W_OVERLAP = {m.coef_[0][1]:.3f}")
    print(f"SUPPORT_MAX_RISK = {t_cv:.3f}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.8)
