import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)


def metrics(y, s, thr=0.5):
    y = np.asarray(y)
    p = (np.asarray(s) >= thr).astype(int)
    out = dict(
        acc=accuracy_score(y, p),
        precision=precision_score(y, p, zero_division=0),
        recall=recall_score(y, p, zero_division=0),
        f1=f1_score(y, p, zero_division=0),
        auc=roc_auc_score(y, s) if len(set(y)) > 1 else float("nan"),
    )
    return out


def per_generator(preds):
    """preds: DataFrame[label, generator, score]. Each fake generator is scored against ALL real test images."""
    real = preds[preds.label == 0]
    rows = []
    for g in sorted(set(preds.generator) - {"real"}):
        sub = pd.concat([real, preds[preds.generator == g]])
        m = metrics(sub.label, sub.score)
        m["generator"] = g
        m["n_fake"] = int((sub.generator == g).sum())
        rows.append(m)
    return pd.DataFrame(rows)


def overall(preds):
    return metrics(preds.label, preds.score)


def confusion(preds, thr=0.5):
    return confusion_matrix(preds.label, (preds.score >= thr).astype(int), labels=[0, 1])


def mean_ci(values, conf=0.95):
    """Mean and t-based confidence half-width across seeds."""
    from scipy import stats
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float("nan")
    h = stats.sem(v) * stats.t.ppf((1 + conf) / 2, len(v) - 1)
    return float(v.mean()), float(h)
