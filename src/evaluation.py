"""Metrics for an imbalanced, cost-sensitive decision problem.

PR-AUC (average precision) is the primary ranking metric because, with a 3.2%
base rate, ROC-AUC is dominated by the many easy negatives (Saito and
Rehmsmeier, 2015). Threshold metrics are always reported together with the
threshold that produced them, and the threshold itself is chosen from
out-of-fold predictions by minimising expected misclassification cost.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

PER = 1000  # costs and alert counts are expressed per 1,000 firms screened


def confusion_counts(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    """True/false positives and negatives for hard predictions."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def expected_cost(y: np.ndarray, score: np.ndarray, thr: float, ratio: float) -> float:
    """Cost per 1,000 firms when a missed bankruptcy costs ``ratio`` false alarms."""
    _, fp, fn, _ = confusion_counts(y, (score >= thr).astype(int))
    return (ratio * fn + fp) / len(y) * PER


def candidate_thresholds(score: np.ndarray) -> np.ndarray:
    """All distinct scores plus a value above the maximum (= predict nobody)."""
    uniq = np.unique(score)
    return np.append(uniq, np.inf)


def cost_curve(y: np.ndarray, score: np.ndarray, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Expected cost at every candidate threshold (vectorised via sorting)."""
    thr = candidate_thresholds(score)
    order = np.argsort(score)
    s_sorted, y_sorted = score[order], y[order]
    # number of positives/negatives strictly below each threshold
    idx = np.searchsorted(s_sorted, thr, side="left")
    pos_below = np.concatenate([[0], np.cumsum(y_sorted)])[idx]
    neg_below = idx - pos_below
    fn = pos_below
    fp = (len(y) - y.sum()) - neg_below
    return thr, (ratio * fn + fp) / len(y) * PER


def optimal_threshold(y: np.ndarray, score: np.ndarray, ratio: float) -> float:
    """Threshold minimising expected cost; ties resolved by the middle of the
    optimal range, which is less sensitive to sampling noise than its edge."""
    thr, cost = cost_curve(np.asarray(y), np.asarray(score), ratio)
    best = np.flatnonzero(np.isclose(cost, cost.min()))
    t = thr[best[len(best) // 2]]
    return float(t if np.isfinite(t) else 1.0 + 1e-9)


def fbeta_threshold(y: np.ndarray, score: np.ndarray, beta: float = 2.0) -> float:
    """Threshold maximising F-beta (beta=2 treats recall as twice as important as precision)."""
    thr = np.quantile(score, np.linspace(0.5, 0.999, 300))
    vals = [fbeta_score(y, (score >= t).astype(int), beta=beta, zero_division=0) for t in thr]
    return float(thr[int(np.argmax(vals))])


def threshold_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict[str, float]:
    """Confusion-matrix metrics at one threshold, plus operational counts."""
    y = np.asarray(y)
    pred = (np.asarray(score) >= thr).astype(int)
    tn, fp, fn, tp = confusion_counts(y, pred)
    n = len(y)
    return {
        "threshold": float(thr),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": fbeta_score(y, pred, beta=1, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "mcc": matthews_corrcoef(y, pred) if pred.any() and not pred.all() else 0.0,
        "accuracy": (tp + tn) / n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "alerts_per_1000": (tp + fp) / n * PER,
        "missed_per_1000": fn / n * PER,
    }


def ranking_metrics(y: np.ndarray, score: np.ndarray, probabilistic: bool = True) -> dict:
    """PR-AUC and ROC-AUC (plus Brier score when scores are probabilities)."""
    out = {
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
    }
    if probabilistic:
        out["brier"] = brier_score_loss(y, np.clip(score, 0, 1))
    return out


def brier_skill(y: np.ndarray, prob: np.ndarray) -> float:
    """1 - Brier / Brier(climatology); >0 means better than predicting the base rate."""
    ref = brier_score_loss(y, np.full(len(y), np.mean(y)))
    return 1.0 - brier_score_loss(y, prob) / ref


def stratified_bootstrap(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    stat: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Resample positives and negatives separately (keeps the 3.2% rate in every
    replicate) and evaluate ``stat`` for every model on the SAME resample, so
    paired differences between models are valid."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = {k: np.empty(n_boot) for k in scores}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for k, s in scores.items():
            out[k][b] = stat(y[idx], np.asarray(s)[idx])
    return out


def calibration_slope_intercept(y: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration of y on logit(p): slope 1 and intercept 0 mean
    perfect calibration; slope < 1 means over-confident (too extreme) scores."""
    from sklearn.linear_model import LogisticRegression

    p = np.clip(prob, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def expected_calibration_error(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    """Weighted mean |observed rate - mean prediction| over quantile bins."""
    edges = np.unique(np.quantile(prob, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, len(edges) - 2)
    err = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - prob[m].mean())
    return float(err)


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile confidence interval."""
    a = (1 - level) / 2
    return float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))
